# SPDX-License-Identifier: Apache-2.0
"""Stream BF16 safetensors into a rank's graph, including split PLE and per-expert checkpoints."""

import json
from pathlib import Path

import torch
from safetensors import safe_open


class Checkpoint:
    def __init__(self, path):
        self.path = Path(path)
        index = self.path / "model.safetensors.index.json"
        if index.exists():
            entries = json.loads(index.read_text())["weight_map"]
        else:
            with safe_open(self.path / "model.safetensors", framework="pt") as file:
                entries = dict.fromkeys(file.keys(), "model.safetensors")
        self.files = {
            k.removeprefix("model.language_model.").removeprefix("model."): (k, v)
            for k, v in entries.items()
        }

    def read(self, name, rows=None):
        key, file = self.files[name]
        with safe_open(self.path / file, framework="pt") as f:
            value = f.get_tensor(key) if rows is None else f.get_slice(key)[rows]
        if value.dtype not in (torch.bfloat16, torch.float32):
            raise ValueError(f"{key}: expected BF16 or FP32, found {value.dtype}")
        return value

    def table(self, name, rows, rank, tp):
        start = rows * rank
        if name in self.files:
            return self.read(name, slice(start, start + rows))
        base = name.removesuffix("weight") + "shard_"
        parts = [k for k in self.files if k.startswith(base) and k.endswith(".weight")]
        if not parts or len(parts) % tp:
            raise ValueError(f"{name}: PLE parts must divide evenly across ranks")
        n = len(parts) // tp
        return torch.cat(
            [self.read(f"{base}{i}.weight") for i in range(rank * n, (rank + 1) * n)]
        )

    def expert(self, name, c, rank, tp):
        prefix, proj = name.rsplit(".", 1)
        gate_up = proj == "gate_up_proj"
        width = c.moe_intermediate_size
        if name in self.files:
            tensor = self.read(name)
            if not gate_up:
                return tensor.chunk(tp, -1)[rank]
            gate, up = tensor.chunk(2, 1)
            return torch.cat([t.chunk(tp, 1)[rank] for t in (gate, up)], 1)
        span = slice(rank * width // tp, (rank + 1) * width // tp)

        def one(i):
            base = f"{prefix}.{i}."
            if gate_up:
                return torch.cat(
                    [
                        self.read(base + p + ".weight", span)
                        for p in ("gate_proj", "up_proj")
                    ]
                )
            return self.read(base + "down_proj.weight")[:, span].contiguous()

        return torch.stack([one(i) for i in range(c.num_experts)])

    def load(self, model, rank, device):
        tp, c = model.tp, model.config
        if not 0 <= rank < tp:
            raise ValueError("rank outside tensor parallel group")
        for i, layer in enumerate(model.layers):
            if layer.ple is None:
                continue
            layout = layer.ple.layout
            for field, expected in (
                ("layer_multipliers", layout.multipliers),
                ("ngram_heads_vocab_sizes", layout.head_vocab_sizes),
                ("ngram_heads_offsets", layout.head_offsets),
            ):
                name = f"layers.{i}.ple.ple_embedding.{field}"
                if name in self.files:
                    key, file = self.files[name]
                    with safe_open(self.path / file, framework="pt") as f:
                        if not torch.equal(
                            f.get_tensor(key).flatten(),
                            torch.tensor(expected, device="cpu"),
                        ):
                            raise ValueError(
                                f"{key} disagrees with the PLE hash layout"
                            )
        for name, param in model.named_parameters():
            if ".ngram_embedding." in name:
                tensor = self.table(name, param.shape[0], rank, tp)
            elif ".experts." in name:
                tensor = self.expert(name, c, rank, tp)
            else:
                tensor = shard(self.read(name), name, c, rank, tp)
            if tensor.shape != param.shape:
                raise ValueError(
                    f"{name}: expected {param.shape}, found {tensor.shape}"
                )
            module, _, attr = name.rpartition(".")
            value = tensor.contiguous().to(device=device, dtype=param.dtype)
            setattr(
                model.get_submodule(module),
                attr,
                torch.nn.Parameter(value, requires_grad=False),
            )


def shard(t, name, c, rank, tp):
    if name == "lm_head.weight":
        return t.chunk(tp)[rank]
    if ".linear_attn." in name:
        if name.endswith(("in_proj_qkv.weight", "conv1d.weight")):
            k = c.linear_key_head_dim * c.linear_num_key_heads
            v = c.linear_value_head_dim * c.linear_num_value_heads
            return torch.cat([part.chunk(tp)[rank] for part in t.split((k, k, v))])
        if name.endswith("out_proj.weight"):
            return t.chunk(tp, 1)[rank]
        if not name.endswith("norm.weight"):
            return t.chunk(tp)[rank]
    if ".self_attn." in name:
        if name.endswith(("k_proj.weight", "v_proj.weight")):
            groups = min(tp, c.num_key_value_heads)
            return t.chunk(groups)[rank * groups // tp]
        if name.endswith("q_proj.weight"):
            return t.chunk(tp)[rank]
        if name.endswith("o_proj.weight"):
            return t.chunk(tp, 1)[rank]
    return t
