# SPDX-License-Identifier: Apache-2.0
"""Compare selected real Qwen4 weights on synthetic CPU inputs with Transformers."""

import argparse
import copy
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
            a = torch.zeros(c.linear_conv_kernel_dim - 1, layer.conv1d.in_channels)
            b = torch.zeros(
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
            a = torch.zeros(2 * len(inputs), layer.c.num_key_value_heads, c.head_dim)
            b = torch.zeros_like(a)
        # Split inside a chunk, then exercise single-token decode with the saved state.
        for stops in ((129,), (63, 128, 129)):
            summed = torch.zeros_like(expected)
            for part in modules:
                state = (a, b)
                start = 0
                for end in stops:
                    sl = slice(start, end)
                    args = (
                        ()
                        if gdn
                        else (positions[sl], angles[sl].cos(), angles[sl].sin())
                    )
                    output, *state = part(
                        inputs[sl], *args, *state, torch.tensor(end - start)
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
    base = prefix + "experts."
    packed = {}
    if s.precision == "fp8":
        split = {}
        for j, expert in enumerate(chosen):
            for proj in ("gate", "up", "down"):
                key = f"{expert}.{proj}_proj.weight"
                split[f"experts.{j}.{proj}_proj.weight"] = dequantize(s, base + key)
        for proj in ("gate", "up", "down"):
            packed[proj] = torch.stack(
                [split[f"experts.{j}.{proj}_proj.weight"] for j in range(len(chosen))]
            )
        packed = {
            "gate_up_proj": torch.cat((packed["gate"], packed["up"]), 1),
            "down_proj": packed["down"],
        }
        local = split
    else:
        for proj in ("gate_up_proj", "down_proj"):
            packed[proj] = torch.stack(
                [s.tensor(base + proj, row=j).float() for j in chosen]
            )
        local = {"experts." + k: v for k, v in packed.items()}
    ref = hf.Qwen4MoeTextExperts(cfg)
    ref.load_state_dict(packed)
    expected = ref(x, local_ids, scores)
    actual = torch.zeros_like(expected)
    with TemporaryDirectory() as directory:
        save_file(local, Path(directory) / "model.safetensors")
        ckpt = Checkpoint(directory)
        with torch.device("meta"):
            experts = Experts(cfg, tp)
        for rank in range(tp):
            experts.load_state_dict(
                {k: ckpt.expert("experts." + k, cfg, rank, tp) for k in packed},
                assign=True,
            )
            actual += experts(x, local_ids, scores)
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
