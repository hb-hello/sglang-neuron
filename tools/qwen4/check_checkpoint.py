# SPDX-License-Identifier: Apache-2.0
"""Validate pinned Qwen4 headers and exercise the text loader with storage-free tensors."""

import argparse
import math
from collections import Counter, defaultdict
from types import SimpleNamespace

import torch

from sglang_neuron.models.qwen4.model import Qwen4
from sglang_neuron.models.qwen4.weights import Checkpoint
from tools.kernels.qwen4_compile import configuration
from tools.qwen4.fetch_tensors import Snapshot, arguments

PREFIX = "model.language_model.layers."
WIDTH = {"BF16": 2, "F32": 4, "F8_E4M3": 1, "I64": 8}


def validate_headers(s):
    by_file = defaultdict(list)
    for key, entry in s.tensors.items():
        shape, dtype = entry["shape"], entry["dtype"]
        if dtype not in WIDTH or any(type(d) is not int or d <= 0 for d in shape):
            raise ValueError(f"{key}: invalid shape or dtype")
        start, end = entry["data_offsets"]
        if (
            type(start) is not int
            or type(end) is not int
            or end - start != math.prod(shape) * WIDTH[dtype]
        ):
            raise ValueError(f"{key}: invalid byte span")
        by_file[s.files[key]].append((start, end, key))
    total = 0
    for file, spans in by_file.items():
        cursor = 0
        for start, end, key in sorted(spans):
            if start != cursor:
                raise ValueError(f"{file}: gap or overlap at {key}")
            cursor = end
        if s.starts[file] + cursor != s.sizes[file]:
            raise ValueError(f"{file}: incorrect file length")
        total += cursor
    if total != s.index["metadata"]["total_size"]:
        raise ValueError("tensor bytes disagree with index total_size")
    return total


def require(s, key, dtype, shape):
    item = s.tensors.get(key)
    if not item or item["dtype"] != dtype or item["shape"] != shape:
        raise ValueError(f"{key}: expected {dtype} {shape}, got {item}")


def validate_config(s):
    raw = s.config
    c = raw["text_config"]
    if raw["model_type"] != "qwen4_moe" or c["dtype"] != "bfloat16":
        raise ValueError("expected Qwen4 MoE with BF16 activations")
    defaults = vars(configuration(SimpleNamespace(config=None, layers=40)))
    for k, expected in defaults.items():
        actual = c.get(k)
        if k == "rope_parameters":
            actual = {name: actual.get(name) for name in expected}
        if actual != expected:
            raise ValueError(
                f"{k}: checkpoint {actual} differs from compiler default {expected}"
            )
    quant = raw.get("quantization_config") or c.get("quantization_config")
    if s.precision == "fp8":
        if (
            not quant
            or quant["quant_method"] != "fp8"
            or quant["weight_block_size"] != [128, 128]
        ):
            raise ValueError("expected FP8 with 128x128 blocks")
        c = {**c, "neuron_checkpoint_format": "fp8"}
    elif quant:
        raise ValueError("unexpected quantization")
    return SimpleNamespace(**c)


def validate_layout(s, c):
    fp8 = s.precision == "fp8"
    h, w, e = c.hidden_size, c.moe_intermediate_size, c.num_experts
    for i in range(c.num_hidden_layers):
        base = f"{PREFIX}{i}.mlp.experts."
        if not fp8:
            require(s, base + "gate_up_proj", "BF16", [e, 2 * w, h])
            require(s, base + "down_proj", "BF16", [e, h, w])
            continue
        for j in range(e):
            for proj, shape in (("gate", [w, h]), ("up", [w, h]), ("down", [h, w])):
                name = f"{base}{j}.{proj}_proj.weight"
                require(s, name, "F8_E4M3", shape)
                require(
                    s, name + "_scale_inv", "F32", [(n + 127) // 128 for n in shape]
                )
    for i in c.ple_layer_ids:
        base = f"{PREFIX}{i - 1}.ple.ple_embedding.ngram_embedding."
        if fp8:
            require(s, base + "weight_scale", "BF16", [1])
            scale = s.tensor(base + "weight_scale").item()
            if not math.isfinite(scale) or scale <= 0:
                raise ValueError(f"{base}invalid PLE scale")


class MetaCheckpoint(Checkpoint):
    """Use the production slicing and assembly code. Only the small PLE constants have values."""

    storage_device = "meta"

    def __init__(self, s, model):
        super().__init__(s.path)
        self.snapshot = s
        self.used = set()
        for i, layer in enumerate(model.layers):
            if layer.ple is None:
                continue
            layout = layer.ple.layout
            base = f"layers.{i}.ple.ple_embedding."
            for field, expected in (
                ("layer_multipliers", layout.multipliers),
                ("ngram_heads_vocab_sizes", layout.head_vocab_sizes),
                ("ngram_heads_offsets", layout.head_offsets),
            ):
                key, _ = self.files.pop(base + field)
                require(s, key, "I64", [len(expected)])
                if s.tensor(key).tolist() != list(expected):
                    raise ValueError(f"{key}: wrong PLE hash constants")
                self.used.add(key)
            parts = model.config.split_ngram_parts
            rows, dim = layer.ple.ple_embedding.ngram_embedding.weight.shape
            if rows * model.tp % parts:
                raise ValueError("uneven PLE shards")
            for j in range(parts):
                key, _ = self.files[f"{base}ngram_embedding.shard_{j}.weight"]
                require(
                    s,
                    key,
                    "BF16" if s.precision == "bf16" else "F8_E4M3",
                    [rows * model.tp // parts, dim],
                )

    def _scale(self, name, shape):
        key, _ = self.files[name]
        expert = ".experts." in name
        require(self.snapshot, key, "F32" if expert else "BF16", list(shape))
        self.used.add(key)
        if expert:
            return torch.empty(shape, device="meta")
        return self.snapshot.tensor(key).float()

    def _meta(self, name, rows, stored, dtype):
        key, _ = self.files[name]
        item = self.snapshot.tensors[key]
        if item["dtype"] != stored:
            raise ValueError(f"{key}: unexpected dtype {item['dtype']}")
        self.used.add(key)
        value = torch.empty(item["shape"], device="meta", dtype=dtype)
        return value if rows is None else value[rows]

    def codes(self, name, rows=None):
        return self._meta(name, rows, "F8_E4M3", torch.uint8)

    def read(self, name, rows=None):
        if self.fp8 and ".ngram_embedding." in name:
            return self.codes(name, rows)
        return self._meta(name, rows, "BF16", torch.bfloat16)


def validate(s, degrees, target="trn3"):
    total = validate_headers(s)
    c = validate_config(s)
    c.neuron_fp8_target = target
    validate_layout(s, c)
    print(
        f"{s.precision}: {len(s.starts)} shards, {len(s.tensors)} tensors, {total} payload bytes"
    )
    for tp in degrees:
        if tp <= 0:
            raise ValueError("TP must be positive")
        with torch.device("meta"):
            model = Qwen4(c, 2048, tp=tp).bfloat16()
        checkpoint = MetaCheckpoint(s, model)
        for rank in range(tp):
            checkpoint.load(model, rank, "meta")
        skipped = Counter()
        for key in s.tensors.keys() - checkpoint.used:
            if key.startswith("model.visual."):
                skipped["vision"] += 1
            elif key.startswith("mtp."):
                skipped["mtp"] += 1
            elif key.startswith(PREFIX) and ".self_attn.indexer." in key:
                skipped["indexer"] += 1
            else:
                raise ValueError(f"unconsumed tensor {key}")
        size = sum(p.numel() * p.element_size() for p in model.parameters()) / 2**30
        print(
            f"TP{tp}: {len(checkpoint.used)} inputs, {size:.2f} GiB per rank, excluded {dict(skipped)}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    arguments(parser)
    parser.add_argument("--tp", type=int, nargs="+", default=[1, 8])
    parser.add_argument("--target", choices=("trn2", "trn3"), default="trn3")
    args = parser.parse_args()
    validate(Snapshot(args.cache, args.precision, args.offline), args.tp, args.target)
