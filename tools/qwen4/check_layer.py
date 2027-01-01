# SPDX-License-Identifier: Apache-2.0
"""CPU check of a complete Qwen4 decoder layer with the pinned BF16 or FP8 checkpoint."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from transformers.models.qwen4_moe import modeling_qwen4_moe as hf

from sglang_neuron.models.qwen4.model import Layer
from sglang_neuron.models.qwen4.weights import Checkpoint
from tools.qwen4.check_checkpoint import PREFIX, validate_config, validate_headers
from tools.qwen4.check_components import compare
from tools.qwen4.fetch_tensors import INDEX, Snapshot, arguments


def fetch_experts(snapshot, path):
    """Coalesce adjacent expert tensors into bounded reads instead of 1,536 requests."""
    index = {}
    ranges = sorted(
        (snapshot.files[k], *v["data_offsets"], k)
        for k, v in snapshot.tensors.items()
        if k.startswith(PREFIX + "0.mlp.experts.")
    )
    while ranges:
        file, start, end, _ = ranges[0]
        n = 1
        for other, lo, hi, _ in ranges[1:]:
            if other != file or lo != end or hi - start > 32 << 20:
                break
            n += 1
            end = hi
        data = bytearray(
            snapshot.read(file, snapshot.starts[file] + start, end - start)
        )
        tensors = {}
        part = f"part-{len(index)}.safetensors"
        for _, lo, hi, k in ranges[:n]:
            entry = snapshot.tensors[k]
            dtype = {"F8_E4M3": torch.float8_e4m3fn, "F32": torch.float32}[
                entry["dtype"]
            ]
            tensors[k] = torch.frombuffer(
                memoryview(data)[lo - start : hi - start], dtype=dtype
            ).reshape(entry["shape"])
            index[k] = part
        save_file(tensors, path / part)
        ranges = ranges[n:]
    (path / INDEX).write_text(json.dumps({"weight_map": index}))
    (path / "config.json").write_text(json.dumps(snapshot.config))


def load_fp8_experts(snapshot, c):
    with TemporaryDirectory() as folder:
        path = Path(folder)
        fetch_experts(snapshot, path)
        checkpoint = Checkpoint(path)

        def raw(name):
            key, file = checkpoint.files[name]
            with safe_open(path / file, framework="pt") as f:
                return f.get_tensor(key)

        w, h = c.moe_intermediate_size, c.hidden_size
        gate_up = torch.empty(c.num_experts, 2 * w, h)
        down = torch.empty(c.num_experts, h, w)
        gate, up = gate_up.chunk(2, 1)
        for i in range(c.num_experts):
            for proj, target in (("gate", gate), ("up", up), ("down", down)):
                name = f"layers.0.mlp.experts.{i}.{proj}_proj.weight"
                value = checkpoint.read(name)
                scale = (
                    raw(name + "_scale_inv")
                    .repeat_interleave(128, 0)
                    .repeat_interleave(128, 1)
                )
                expected = (raw(name).float() * scale).bfloat16()
                torch.testing.assert_close(value, expected, atol=0, rtol=0)
                target[i].copy_(value)
        expanded = {"mlp.experts.gate_up_proj": gate_up, "mlp.experts.down_proj": down}
        base = "layers.0.mlp.experts."
        stored = {
            f"mlp.experts.{k}_proj": checkpoint.expert(
                f"{base}{k}_proj", c, 0, 1, raw=True
            )
            for k in ("gate_up", "down")
        }
        for k in ("gate_up_scale", "down_scale"):
            stored[f"mlp.experts.{k}"] = checkpoint.expert_scale(base + k, c, 0, 1)
        return expanded, stored


def load_weights(snapshot, c):
    """Expanded FP32 weights for Transformers, and any FP8 expert storage for our layer.

    Both implementations share every other weight. Large tensors load in bounded ranges.
    """
    prefix = PREFIX + "0."
    fp8 = snapshot.precision == "fp8"
    weights, stored = load_fp8_experts(snapshot, c) if fp8 else ({}, {})
    for key, entry in snapshot.tensors.items():
        if not key.startswith(prefix):
            continue
        name = key[len(prefix) :]
        if fp8 and ".experts." in name:
            continue
        if entry["dtype"] != "BF16":
            raise ValueError(f"expected BF16 for {key}")
        if ".experts." not in name:
            weights[name] = snapshot.tensor(key).float()
            continue
        file = snapshot.files[key]
        begin, end = entry["data_offsets"]
        result = torch.empty(entry["shape"])
        for start in range(begin, end, 32 << 20):
            size = min(32 << 20, end - start)
            data = snapshot.read(file, snapshot.starts[file] + start, size)
            offset = (start - begin) // 2
            result.view(-1)[offset : offset + size // 2].copy_(
                torch.frombuffer(bytearray(data), dtype=torch.bfloat16)
            )
        weights[name] = result
    return weights, stored


def capture(module):
    """Record each block before its output is folded into the residual streams."""
    traces = {}
    for name in ("attn_hyper_connection", "linear_attn", "mlp_hyper_connection", "mlp"):
        traces[name] = []

        def record(_, inputs, output, rows=traces[name]):
            rows.append(output[0] if isinstance(output, tuple) else output)

        getattr(module, name).register_forward_hook(record)
    return traces


@torch.no_grad()
def check_layer(snapshot):
    validate_headers(snapshot)
    validate_config(snapshot)
    c = hf.Qwen4MoeTextConfig(**snapshot.config["text_config"])
    c._experts_implementation = "eager"
    if snapshot.precision == "fp8":
        c.neuron_checkpoint_format = "fp8"
    with torch.device("meta"):
        reference = hf.Qwen4MoeTextDecoderLayer(c, 0)
        layer = Layer(c, 0, 1, None)
    weights, stored = load_weights(snapshot, c)
    for module, values in ((reference, weights), (layer, {**weights, **stored})):
        module.load_state_dict(values, assign=True)
        module.eval()

    tokens = torch.tensor([17, 42, 1234, 17, 17, 17, 19999, 57])
    unique, inverse = tokens.unique(return_inverse=True)
    x = torch.stack(
        [
            snapshot.tensor("model.language_model.embed_tokens.weight", row=i)
            for i in unique.tolist()
        ]
    )
    streams = x.float()[inverse].repeat(1, c.hc_count)
    baseline, actual = capture(reference), capture(layer)
    expected = reference(streams[None], position_embeddings=None)[0]
    state = (
        torch.zeros(
            1, c.linear_conv_kernel_dim - 1, layer.linear_attn.conv1d.in_channels
        ),
        torch.zeros(
            1, c.linear_num_value_heads, c.linear_key_head_dim, c.linear_value_head_dim
        ),
        None,
    )
    outputs = []
    for start, end in ((0, 7), (7, 8)):
        output, state = layer(
            streams[start:end],
            tokens[start:end],
            torch.arange(start, end),
            None,
            None,
            torch.tensor([end - start]),
            0,
            None,
            state,
        )
        outputs.append(output)
    for name, rows in actual.items():
        compare(name, torch.cat(rows), baseline[name][0][0])
    compare("decoder layer 0, prefill + decode", torch.cat(outputs), expected)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    arguments(parser)
    args = parser.parse_args()
    check_layer(Snapshot(args.cache, args.precision, args.offline))
