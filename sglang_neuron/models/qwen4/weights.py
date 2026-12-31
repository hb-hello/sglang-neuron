# SPDX-License-Identifier: Apache-2.0
"""Load BF16 or FP8 Qwen4 safetensors into one rank. An FP8 graph keeps PLE and expert codes."""

import json
from pathlib import Path

import torch
from safetensors import safe_open

from .checkpoint_format import BLOCK, row_scaled, scale_step, uses_fp8


def e4m3_bytes(name, value, shape):
    if value.dtype != torch.float8_e4m3fn or len(shape) != 2:
        raise ValueError(f"{name}: expected an E4M3 FP8 matrix")
    # Reinterpret the bytes. A dtype conversion would round the values.
    codes = value.view(torch.uint8)
    if ((codes & 0x7F) == 0x7F).any():
        raise ValueError(f"{name}: NaN in an FP8 weight")
    return codes


def quantize_rows(weight):
    """vLLM-Neuron Qwen4 row scaling for the Trn2 E4M3 range."""
    peak = weight.abs().amax(dim=1, keepdim=True)
    scale = torch.where(peak > 0, peak / 240, torch.ones_like(peak))
    if not weight.is_meta and not (torch.isfinite(scale) & (scale > 0)).all():
        raise ValueError("invalid Trn2 FP8 row scale")
    codes = (weight / scale).clamp_(-240, 240).to(torch.float8_e4m3fn)
    return codes.view(torch.uint8), scale


class Checkpoint:
    storage_device = "cpu"

    def __init__(self, path):
        self.path = Path(path)
        config = self.path / "config.json"
        self.fp8 = config.exists() and uses_fp8(json.loads(config.read_text()))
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

    def _scale(self, name, shape):
        if name not in self.files:
            raise ValueError(f"missing FP8 scale {name}")
        key, file = self.files[name]
        with safe_open(self.path / file, framework="pt") as f:
            scale = f.get_tensor(key)
        if (
            scale.shape != shape
            or scale.dtype not in (torch.bfloat16, torch.float32)
            or not (torch.isfinite(scale) & (scale > 0)).all()
        ):
            raise ValueError(
                f"{key}: expected finite positive FP8 scales of shape {shape}"
            )
        return scale.float()

    def ple_scale(self, name):
        """The BF16 scale shared by every row of an FP8 PLE table."""
        name = name.removesuffix("weight") + "weight_scale"
        scale = self._scale(name, (1,))
        if not torch.equal(scale.bfloat16().float(), scale):
            raise ValueError(f"{name}: FP8 scale is not exact in BF16")
        return scale.bfloat16()

    def _tensor(self, name, rows=None):
        """The stored tensor or a slice of it, and its full shape."""
        key, file = self.files[name]
        with safe_open(self.path / file, framework="pt") as f:
            source = f.get_slice(key)
            value = f.get_tensor(key) if rows is None else source[rows]
            return value, source.get_shape()

    def codes(self, name, rows=None):
        """The raw E4M3 bytes of an FP8 matrix as uint8."""
        return e4m3_bytes(name, *self._tensor(name, rows))

    def read(self, name, rows=None):
        """PLE codes, or a BF16 tensor. FP8 experts expand here only for a BF16 graph."""
        value, shape = self._tensor(name, rows)
        if self.fp8 and ".ngram_embedding." in name:
            return e4m3_bytes(name, value, shape)
        if self.fp8 and ".experts." in name:
            e4m3_bytes(name, value, shape)  # Same checks as the raw path.
            return self._expand(name, value, shape, rows).bfloat16()
        if value.dtype not in (torch.bfloat16, torch.float32):
            raise ValueError(f"{name}: expected BF16 or FP32, found {value.dtype}")
        return value

    def _expand(self, name, value, shape, rows):
        scale = self._scale(
            name + "_scale_inv", tuple((n + BLOCK - 1) // BLOCK for n in shape)
        )
        # TP can split a block (64 channels per rank at TP8). Expand
        # scales only over this rank's rows/columns using global offsets.
        spans = rows if isinstance(rows, tuple) else (rows, None)
        for axis, span in enumerate(spans):
            indices = torch.arange(shape[axis], device="cpu")
            if span is not None:
                indices = indices[span]
            scale = scale.index_select(axis, indices // BLOCK)
        return value.float().mul_(scale)

    def row_experts(self, prefix, c, rank, tp):
        """Requantize one layer on CPU, with FP32 scratch for one projection at a time."""
        w, h, e = c.moe_intermediate_size, c.hidden_size, c.num_experts
        i = w // tp
        span = slice(rank * i, (rank + 1) * i)

        gate_up = torch.empty(
            (e, 2 * i, h), device=self.storage_device, dtype=torch.uint8
        )
        down = gate_up.new_empty(e, i, h)
        gate_scale = gate_up.new_empty(e, 2 * i, 1, dtype=torch.float32)
        down_scale = gate_scale.new_empty(e, 1, h)

        def project(name, shape, rows):
            codes = self.codes(name, rows)
            expected = shape if rows is None else (i, h)
            if codes.shape != expected:
                raise ValueError(f"{name}: expected {expected}, found {codes.shape}")
            value = self._expand(name, codes.view(torch.float8_e4m3fn), shape, rows)
            return quantize_rows(value)

        for j in range(e):
            base = f"{prefix}.{j}."
            for k, proj in enumerate(("gate", "up")):
                codes, scale = project(base + proj + "_proj.weight", (w, h), span)
                gate_up[j, k * i : (k + 1) * i] = codes
                gate_scale[j, k * i : (k + 1) * i] = scale
            # A down row spans all TP ranks. Scale it before slicing so the
            # row has exactly the same encoding at every TP degree.
            codes, scale = project(base + "down_proj.weight", (h, w), None)
            down[j] = codes[:, span].T
            down_scale[j] = scale.T
        return {
            "gate_up_proj": gate_up,
            "gate_up_scale": gate_scale,
            "down_proj": down,
            "down_scale": down_scale,
        }

    def table(self, name, rows, rank, tp):
        start = rows * rank
        if name in self.files:
            return self.read(name, slice(start, start + rows))
        base = name.removesuffix("weight") + "shard_"
        parts = [k for k in self.files if k.startswith(base) and k.endswith(".weight")]
        if not parts or len(parts) % tp:
            raise ValueError(f"{name}: PLE parts must divide evenly across ranks")
        n = len(parts) // tp
        # Fill one rank in place so the PLE parts do not coexist
        # with a second multi-GiB concatenation of the same table.
        if rows % n:
            raise ValueError(f"{name}: uneven PLE rows")
        for j in range(n):
            part = self.read(f"{base}{rank * n + j}.weight")
            if j == 0:
                table = part.new_empty((rows, part.size(1)))
            if part.shape != (rows // n, table.size(1)):
                raise ValueError(f"{name}: unexpected PLE part shape {part.shape}")
            table[j * (rows // n) : (j + 1) * (rows // n)].copy_(part)
        return table

    def expert(self, name, c, rank, tp, raw=False):
        """One rank's slice of every expert, in BF16 or as raw FP8 codes. Raw down weights are transposed."""
        read = self.codes if raw else self.read
        prefix, proj = name.rsplit(".", 1)
        gate_up = proj == "gate_up_proj"
        width = c.moe_intermediate_size
        if name in self.files:
            tensor = read(name)
            if not gate_up:
                return tensor.chunk(tp, -1)[rank]
            gate, up = tensor.chunk(2, 1)
            return torch.cat([t.chunk(tp, 1)[rank] for t in (gate, up)], 1)
        span = slice(rank * width // tp, (rank + 1) * width // tp)

        def one(i):
            base = f"{prefix}.{i}."
            if gate_up:
                return torch.cat(
                    [read(base + p + ".weight", span) for p in ("gate_proj", "up_proj")]
                )
            down = read(base + "down_proj.weight", (slice(None), span))
            return (down.T if raw else down).contiguous()

        return torch.stack([one(i) for i in range(c.num_experts)])

    def expert_scale(self, name, c, rank, tp):
        """FP32 block scales in the layout of the rank's raw codes."""
        prefix, kind = name.rsplit(".", 1)
        h, i = c.hidden_size, c.moe_intermediate_size // tp
        # Global offsets pick the right block when ranks share one.
        rows = torch.arange(rank * i, (rank + 1) * i, scale_step(i), device="cpu")
        cols = torch.arange(0, h, scale_step(h), device="cpu")
        rows, cols = rows // BLOCK, cols // BLOCK
        blocks = tuple((n + BLOCK - 1) // BLOCK for n in (c.moe_intermediate_size, h))

        def one(j):
            base = f"{prefix}.{j}."
            if kind == "gate_up_scale":
                return torch.cat(
                    [
                        self._scale(base + p + ".weight_scale_inv", blocks)[rows]
                        for p in ("gate_proj", "up_proj")
                    ]
                )[:, cols]
            scale = self._scale(base + "down_proj.weight_scale_inv", blocks[::-1])
            return scale.T[rows][:, cols]

        return torch.stack([one(j) for j in range(c.num_experts)])

    def load(self, model, rank, device):
        tp, c = model.tp, model.config
        if not 0 <= rank < tp:
            raise ValueError("rank outside tensor parallel group")
        for i, layer in enumerate(model.layers):
            # A BF16 graph can expand FP8 experts, but it cannot hold an FP8 PLE table.
            if (layer.mlp.experts.fp8 and not self.fp8) or (
                layer.ple is not None and layer.ple.fp8 != self.fp8
            ):
                raise ValueError(
                    "the storage format of the model and checkpoint differ"
                )
            if layer.ple is None:
                continue
            if self.fp8:
                table = f"layers.{i}.ple.ple_embedding.ngram_embedding.weight"
                layer.ple.ngram_scale = self.ple_scale(table).to(device)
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
        pending = {}  # Consume the codes and scales from one conversion per layer.
        for name, param in model.named_parameters():
            if ".ngram_embedding." in name:
                tensor = self.table(name, param.shape[0], rank, tp)
            elif ".experts." in name and row_scaled(c):
                if not pending:
                    prefix = name.rsplit(".", 1)[0]
                    pending = {
                        f"{prefix}.{key}": value
                        for key, value in self.row_experts(prefix, c, rank, tp).items()
                    }
                tensor = pending.pop(name)
            elif ".experts." in name and name.endswith("_scale"):
                tensor = self.expert_scale(name, c, rank, tp)
            elif ".experts." in name:
                raw = param.dtype == torch.uint8
                tensor = self.expert(name, c, rank, tp, raw)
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
