# SPDX-License-Identifier: Apache-2.0
"""CPU check of a complete Qwen4 decoder layer with the pinned BF16 checkpoint."""

import argparse
from pathlib import Path

import torch
from transformers.models.qwen4_moe import modeling_qwen4_moe as hf

from sglang_neuron.models.qwen4.model import Layer
from tools.qwen4.check_checkpoint import PREFIX, validate_config, validate_headers
from tools.qwen4.check_components import compare
from tools.qwen4.fetch_tensors import Snapshot


def load_weights(snapshot):
    # Fill FP32 storage in bounded ranges. Both CPU implementations share these weights.
    prefix = PREFIX + "0."
    weights = {}
    for key, entry in snapshot.tensors.items():
        if not key.startswith(prefix):
            continue
        name = key[len(prefix) :]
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
    return weights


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
    with torch.device("meta"):
        reference = hf.Qwen4MoeTextDecoderLayer(c, 0)
        layer = Layer(c, 0, 1, None)
    weights = load_weights(snapshot)
    for module in (reference, layer):
        module.load_state_dict(weights, assign=True)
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
        torch.zeros(c.linear_conv_kernel_dim - 1, layer.linear_attn.conv1d.in_channels),
        torch.zeros(
            c.linear_num_value_heads, c.linear_key_head_dim, c.linear_value_head_dim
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
            torch.tensor(end - start),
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
    parser.add_argument("--cache", type=Path, default=Path("build/qwen4-checkpoints"))
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    check_layer(Snapshot(args.cache, offline=args.offline))
