# SPDX-License-Identifier: Apache-2.0
"""Compare selected real Qwen4 weights on synthetic CPU inputs with Transformers."""

import argparse
import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors.torch import save_file
from transformers.models.qwen4_moe import modeling_qwen4_moe as hf

from sglang_neuron.models.qwen4.model import Experts, Layer, Qwen4
from sglang_neuron.models.qwen4.weights import Checkpoint, shard
from tools.qwen4.check_checkpoint import PREFIX, validate_config, validate_headers
from tools.qwen4.fetch_tensors import Snapshot, arguments


def compare(label, actual, expected):
    error = (actual - expected).abs().max().item()
    print(f"{label}: max absolute error {error:.3g}")
    torch.testing.assert_close(actual, expected, rtol=2e-4, atol=2e-5)


def check_attention(s, c, gdn, tp):
    i = 0 if gdn else 3
    name = "linear_attn" if gdn else "self_attn"
    prefix = f"{PREFIX}{i}.{name}."
    weights = {
        k[len(prefix) :]: s.tensor(k).float() for k in s.files if k.startswith(prefix)
    }
    reference = (hf.Qwen4MoeTextGatedDeltaNet if gdn else hf.Qwen4MoeTextAttention)(
        c, i
    ).eval()
    reference.load_state_dict(weights)
    # Use the same projection shards as the device graph at each TP rank.
    with torch.device("meta"):
        layer = getattr(Layer(c, i, tp, None), name)
    modules = []
    for rank in range(tp):
        part = copy.deepcopy(layer)
        part.load_state_dict(
            {k: shard(weights[k], prefix + k, c, rank, tp) for k in part.state_dict()},
            assign=True,
        )
        modules.append(part)
    positions = torch.arange(129)
    if not gdn:
        with torch.device("meta"):
            model = Qwen4(c, tp=tp)
        freq = model.theta ** (-torch.arange(0, model.rotary, 2).float() / model.rotary)
        angles = positions[:, None, None] * freq
        rotary = hf.Qwen4MoeTextRotaryEmbedding(c)
    x = torch.randn(len(positions), c.hidden_size)
    for label, inputs in (("varied", x), ("repeat", x[:1].expand_as(x))):
        if gdn:
            expected = reference(inputs[None])[0]
            a = torch.zeros(1, c.linear_conv_kernel_dim - 1, layer.conv1d.in_channels)
            b = torch.zeros(
                1,
                layer.c.linear_num_value_heads,
                c.linear_key_head_dim,
                c.linear_value_head_dim,
            )
        else:
            mask = hf.create_compression_mask(
                config=c, inputs_embeds=inputs[None], attention_mask=None, cache=None
            )
            expected = reference(
                inputs[None], rotary(inputs, positions[None]), attention_mask=mask
            )[0][0]
            a = torch.zeros(2, layer.c.num_key_value_heads, len(inputs), c.head_dim)
            b = torch.zeros_like(a)
        # Split inside a chunk, then exercise single-token decode with the saved state.
        for stops in ((129,), (63, 128, 129)):
            summed = torch.zeros_like(expected)
            for part in modules:
                state = (a.clone(), b.clone())
                start = 0
                for end in stops:
                    sl = slice(start, end)
                    args = (
                        ()
                        if gdn
                        else (positions[sl], angles[sl].cos(), angles[sl].sin())
                    )
                    count = torch.tensor([end - start])
                    # One page holds the whole sequence, after the reserved page.
                    pages = (torch.ones(1, 1).long(), len(inputs) + positions[sl])
                    output, *state = part(
                        inputs[sl], *args, *state, count, *(() if gdn else (pages,))
                    )
                    summed[sl] += output
                    start = end
            compare(f"{name} TP{tp} {label} {stops}", summed, expected)


def dequantize(s, key):
    weight = s.tensor(key).float()
    scale = s.tensor(key + "_scale_inv")
    rows, cols = weight.shape
    if (
        scale.shape != (rows // 128, cols // 128)
        or not (torch.isfinite(scale) & (scale > 0)).all()
    ):
        raise ValueError(f"{key}: invalid FP8 scale")
    return (
        weight.view(rows // 128, 128, cols // 128, 128) * scale[:, None, :, None]
    ).reshape_as(weight)


def check_trn2(ckpt, cfg, tp, packed, x, ids, scores, baseline):
    """Compare to full rows requantized independently before any sharding."""
    cfg = copy.copy(cfg)
    cfg.neuron_fp8_target = "trn2"
    ref = hf.Qwen4MoeTextExperts(cfg)
    ref.load_state_dict(packed)
    expected = ref(x, ids, scores)
    actual = torch.zeros_like(expected)
    gate, up = packed["gate_up_proj"].chunk(2, 1)
    every = torch.arange(cfg.num_experts)
    for rank in range(tp):
        with torch.device("meta"):
            stored = Experts(cfg, tp)
        stored.load_state_dict(
            ckpt.row_experts("mlp.experts", cfg, rank, tp), assign=True
        )
        for kind, expected_slice in (
            ("gate_up", torch.cat([t.chunk(tp, 1)[rank] for t in (gate, up)], 1)),
            ("down", packed["down_proj"].chunk(tp, 2)[rank].transpose(1, 2)),
        ):
            torch.testing.assert_close(
                stored.select(kind, every, x.dtype), expected_slice, rtol=0, atol=0
            )
        actual += stored(x, ids, scores)
    compare(f"Trn2 routed experts TP{tp}", actual, expected)
    print(
        f"Trn2 relative L2 change from original weights: {(actual - baseline).norm() / baseline.norm():.3%}"
    )


def check_moe(s, c, tp):
    prefix = PREFIX + "0.mlp."
    x = torch.randn(1, c.hidden_size)
    router = hf.Qwen4MoeTextTopKRouter(c)
    router.load_state_dict({"weight": s.tensor(prefix + "gate.weight").float()})
    _, scores, ids = router(x)
    print("layer 0 routed experts", ids.tolist())
    # Keep the actual top-k scores from the full router, remapping only the selected rows.
    chosen = ids[0].tolist()
    local_ids = torch.arange(len(chosen))[None]
    cfg = copy.copy(c)
    cfg.num_experts = len(chosen)
    fp8 = s.precision == "fp8"
    base = prefix + "experts."
    packed = {}
    if fp8:
        local = {}
        trn2 = {}
        for proj in ("gate", "up", "down"):
            reference = []
            rows = []
            for j, expert in enumerate(chosen):
                key = f"{base}{expert}.{proj}_proj.weight"
                # Exercise the actual FP8 loader on raw tensors, independently
                # of the reference's full-matrix broadcast.
                for suffix in ("", "_scale_inv"):
                    local[f"mlp.experts.{j}.{proj}_proj.weight{suffix}"] = s.tensor(
                        key + suffix
                    )
                weight = dequantize(s, key)
                reference.append(weight.bfloat16().float())
                scale = weight.abs().amax(1, keepdim=True) / 240
                scale[scale == 0] = 1
                quant = (weight / scale).to(torch.float8_e4m3fn)
                rows.append((quant.float() * scale).bfloat16().float())
            trn2[proj] = torch.stack(rows)
            packed[proj] = torch.stack(reference)
        packed = {
            "gate_up_proj": torch.cat((packed["gate"], packed["up"]), 1),
            "down_proj": packed["down"],
        }
    else:
        for proj in ("gate_up_proj", "down_proj"):
            packed[proj] = torch.stack(
                [s.tensor(base + proj, row=j).float() for j in chosen]
            )
        local = {"mlp.experts." + k: v for k, v in packed.items()}
    ref = hf.Qwen4MoeTextExperts(cfg)
    ref.load_state_dict(packed)
    expected = ref(x, local_ids, scores)
    actual = torch.zeros_like(expected)
    with TemporaryDirectory() as directory:
        save_file(local, Path(directory) / "model.safetensors")
        (Path(directory) / "config.json").write_text(json.dumps(s.config))
        ckpt = Checkpoint(directory)
        with torch.device("meta"):
            experts = Experts(cfg, tp)
            if fp8:
                raw_cfg = copy.copy(cfg)
                raw_cfg.neuron_checkpoint_format = "fp8"
                stored = Experts(raw_cfg, tp)
        for rank in range(tp):
            gate, up = packed["gate_up_proj"].chunk(2, 1)
            expected_shard = {
                "gate_up_proj": torch.cat(
                    [t.chunk(tp, 1)[rank] for t in (gate, up)], 1
                ),
                "down_proj": packed["down_proj"].chunk(tp, 2)[rank],
            }
            loaded = {
                k: ckpt.expert("mlp.experts." + k, cfg, rank, tp).float()
                for k in packed
            }
            torch.testing.assert_close(loaded, expected_shard, rtol=0, atol=0)
            experts.load_state_dict(loaded, assign=True)
            output = experts(x, local_ids, scores)
            if fp8:
                # The stored codes must decode to exactly the expanded weights. The product uses
                # the transposed down weights, so its FP32 sum can round differently.
                raw = {
                    k: ckpt.expert("mlp.experts." + k, cfg, rank, tp, raw=True)
                    for k in packed
                }
                for k in ("gate_up_scale", "down_scale"):
                    raw[k] = ckpt.expert_scale("mlp.experts." + k, cfg, rank, tp)
                stored.load_state_dict(raw, assign=True)
                every = torch.arange(len(chosen))
                decoded = {
                    "gate_up_proj": stored.select("gate_up", every, x.dtype),
                    "down_proj": stored.select("down", every, x.dtype).transpose(1, 2),
                }
                torch.testing.assert_close(decoded, loaded, rtol=0, atol=0)
                baseline, output = output, stored(x, local_ids, scores)
                compare(f"rank {rank} FP8 storage against BF16", output, baseline)
            actual += output
        if fp8:
            row_weights = {
                "gate_up_proj": torch.cat((trn2.pop("gate"), trn2.pop("up")), 1),
                "down_proj": trn2["down"],
            }
            check_trn2(ckpt, raw_cfg, tp, row_weights, x, local_ids, scores, expected)
    compare(f"routed experts TP{tp}", actual, expected)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    arguments(parser)
    parser.add_argument("--tp", type=int, choices=[1, 8], default=8)
    parser.add_argument(
        "--components",
        nargs="+",
        choices=["gdn", "attention", "moe"],
        default=["gdn", "attention", "moe"],
    )
    args = parser.parse_args()
    s = Snapshot(args.cache, args.precision, args.offline)
    validate_headers(s)
    validate_config(s)
    c = hf.Qwen4MoeTextConfig(**s.config["text_config"])
    c._attn_implementation = "eager"
    c._experts_implementation = "eager"
    for component in args.components:
        torch.manual_seed(42)
        if component == "moe":
            check_moe(s, c, args.tp)
        else:
            check_attention(s, c, component == "gdn", args.tp)


if __name__ == "__main__":
    main()
