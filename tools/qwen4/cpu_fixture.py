# SPDX-License-Identifier: Apache-2.0
"""Miniature checkpoints and references for offline Qwen4 tests and the SGLang CPU server."""

import argparse
import json
from pathlib import Path

import torch
from transformers import Qwen4MoeForCausalLM, Qwen4MoeTextConfig

from sglang_neuron.mem_cache.state_ops import CompiledStateOps
from tools.qwen4.pools import allocate


def tiny():
    c = Qwen4MoeTextConfig(
        vocab_size=512,
        hidden_size=32,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        moe_intermediate_size=16,
        shared_expert_intermediate_size=16,
        num_experts=8,
        num_experts_per_tok=2,
        hc_lowrank=8,
        ple_layer_ids=[2],
        heads_per_ngram=2,
        ngram_vocab_size_base=307,
        eos_token_id=2,
        output_gate_type="sigmoid",
        indexer_head_dim=8,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10000000.0,
            "partial_rotary_factor": 0.5,
            "mrope_section": [1, 1, 0],
        },
    )
    c._attn_implementation = "eager"
    c._experts_implementation = "eager"
    return c


def pair(dtype=torch.float32):
    from sglang_neuron.models.qwen4.model import Qwen4

    torch.manual_seed(42)
    c = tiny()
    ref = Qwen4MoeForCausalLM(c).eval().to(dtype)
    model = Qwen4(c, 128).eval().to(dtype)
    params = {k.removeprefix("model."): v for k, v in ref.named_parameters()}
    model.load_state_dict({k: params[k] for k in model.state_dict()})
    return ref, model


def checkpoint(path, ref, fp8=False, *, trn2=False):
    from safetensors.torch import save_file

    weights = {}
    for name, value in ref.state_dict().items():
        if name.startswith("model."):
            name = "model.language_model." + name[6:]
        if name.endswith("ngram_embedding.weight"):
            # Reach the largest code so that lookups cover magnitudes above 240.
            table_scale = (value.float().abs().max() / 448).bfloat16().reshape(1)
            for i, part in enumerate(value.chunk(8)):
                weights[
                    name.replace(
                        "ngram_embedding.weight", f"ngram_embedding.shard_{i}.weight"
                    )
                ] = part
        elif ".experts." in name:
            prefix, projection = name.rsplit(".", 1)
            for i, expert in enumerate(value):
                base = f"{prefix}.{i}."
                if projection == "gate_up_proj":
                    (
                        weights[base + "gate_proj.weight"],
                        weights[base + "up_proj.weight"],
                    ) = expert.chunk(2)
                else:
                    weights[base + "down_proj.weight"] = expert
        else:
            weights[name] = value
    if fp8:
        # state_dict tensors and the split views above share storage with the
        # reference. Round it to the represented BF16 values for golden IDs.
        for key, value in list(weights.items()):
            if ".experts." in key:
                # All the miniature expert matrices fit inside a single block.
                assert max(value.shape) <= 128
                scale = (value.float().abs().max() / 448).clamp_min(1e-8).reshape(1, 1)
                weights[key + "_scale_inv"] = scale
            elif ".ngram_embedding.shard_" in key:
                scale = table_scale
                weights[key.split("shard_")[0] + "weight_scale"] = scale
            else:
                continue
            encoded = (
                (value.float() / scale.float()).clamp(-448, 448).to(torch.float8_e4m3fn)
            )
            weights[key] = encoded
            decoded = encoded.float() * scale.float()
            if trn2 and ".experts." in key:
                # Independent full-row reference before TP slicing. The file
                # retains the original block codes for the production loader.
                row_scale = decoded.abs().amax(1, keepdim=True) / 240
                row_scale[row_scale == 0] = 1
                decoded = (decoded / row_scale).to(
                    torch.float8_e4m3fn
                ).float() * row_scale
            value.copy_(decoded)
    save_file(weights, path / "model.safetensors")


def reference_checkpoint(path, storage, parallel=False):
    """Save one miniature checkpoint and round the Transformers reference to its loaded weights."""

    config = tiny()
    if parallel:
        config.num_attention_heads = config.linear_num_key_heads = 8
        config.linear_num_value_heads = 16
    torch.manual_seed(123 if parallel else 42)
    ref = Qwen4MoeForCausalLM(config).eval()
    if storage != "fp32":
        ref.bfloat16()
    fp8 = storage.startswith("fp8")
    checkpoint(path, ref, fp8=fp8, trn2=storage == "fp8-trn2")
    if fp8:
        config.neuron_checkpoint_format = "fp8"
        config.neuron_fp8_target = storage.split("-")[1]
        (path / "config.json").write_text(
            json.dumps({"neuron_checkpoint_format": "fp8"})
        )
    return ref


def initial_state(model):
    """Empty state of one request whose KV is a single page."""
    c, weight = model.config, model.embed_tokens.weight
    layers = []
    for layer in model.layers:
        if layer.linear_attn is None:
            heads = layer.self_attn.c.num_key_value_heads
            shape = (2, heads, model.limit, c.head_dim)
            a, b = weight.new_zeros(shape), weight.new_zeros(shape)
        else:
            a = weight.new_zeros(
                1, c.linear_conv_kernel_dim - 1, layer.linear_attn.conv1d.in_channels
            )
            b = weight.new_zeros(
                1,
                c.linear_num_value_heads // model.tp,
                c.linear_key_head_dim,
                c.linear_value_head_dim,
                dtype=torch.float32,
            )
        window = (c.ple_conv_kernel_size - 1) * c.ngram_size
        ple = (
            weight.new_zeros(1, window, c.hc_count * c.hidden_size)
            if layer.ple
            else None
        )
        layers.append((a, b, ple))
    context = weight.new_full((1, c.ngram_size - 1), c.eos_token_id, dtype=torch.int32)
    return context, layers


def run(model, ids, positions, count, state, rank=0):
    """One request's step. Padded tokens write the reserved page."""
    slots = torch.where(
        torch.arange(len(ids), device=ids.device) < count, model.limit + positions, 0
    )
    table = torch.ones((1, 1), dtype=torch.long, device=ids.device)
    return model(ids, positions, count[None], state, (table, slots), rank)


class Requests:
    """Play SGLang's part for a graph: assign pages and state slots, and pad each step to its bucket."""

    def __init__(self, graph, slots=4, pages=16, page=16, compiled=None, **pool):
        self.graph, self.page = graph, page
        self.run = compiled or graph
        self.width = graph.limit // page
        self.slots = slots
        self.state = allocate(graph, slots, pages, page, **pool)
        self.ops = CompiledStateOps()

    def clear(self, slot):
        self.ops.clear_slots(self.state, [slot])

    def copy(self, source, slot):
        self.ops.copy_slots(self.state, [source], [slot])

    def snapshot(self, slot):
        return {name: t[:, slot].clone() for name, t in self.state.items()}

    def step(self, ids, positions, pages, samples, slots, where):
        table = torch.full((len(pages), self.width), -1, dtype=torch.int32)
        for row, owned in zip(table, pages):
            row[: len(owned)] = torch.tensor(owned)
        metadata = {"block_table_tensor": table, "slot_mapping": torch.tensor(where)}
        return self.run(
            input_ids=torch.tensor(ids, dtype=torch.int32),
            positions=torch.tensor(positions),
            attn_metadata={"layers.0.self_attn": metadata},
            sampling_positions=torch.tensor(samples),
            rank=torch.tensor([0], dtype=torch.int32),
            state_reads=torch.tensor(slots[0]),
            state_writes=torch.tensor(slots[1]),
        )

    def prefill(self, ids, start, pages, slot, bucket=None, track=None):
        """Logits after ``ids`` at ``start``, leaving a snapshot in the ``track`` slot."""
        n = len(ids)
        pad = (bucket or n) - n
        where = [
            pages[i // self.page] * self.page + i % self.page
            for i in range(start, start + n)
        ]
        sink = self.slots + 1
        return self.step(
            [*ids, *[0] * pad],
            [*range(start, start + n), *[start + n - 1] * pad],
            [pages],
            [n - 1],
            ([slot], [slot, sink if track is None else track]),
            where + [0] * pad,
        )[0]

    def decode(self, rows, bucket=None):
        """Logits of each (token, position, pages, slot) row."""
        pad = (bucket or len(rows)) - len(rows)
        sink = self.slots + 1
        ids, positions, pages, slots = map(list, zip(*rows))
        where = [
            own[i // self.page] * self.page + i % self.page
            for i, own in zip(positions, pages)
        ]
        return self.step(
            ids + [0] * pad,
            positions + [0] * pad,
            pages + [pages[0][:1]] * pad,
            list(range(len(rows) + pad)),
            (slots + [0] * pad, slots + [sink] * pad),
            where + [0] * pad,
        )[: len(rows)]


def resident_state(model, state, length):
    """Exclude unused KV positions and the reserved page that padded writes may change."""
    history, layers = state
    return history, [
        (a[1, :, :length], b[1, :, :length], ple) if layer.self_attn else (a, b, ple)
        for layer, (a, b, ple) in zip(model.layers, layers)
    ]


@torch.no_grad()
def generate(path, fp8=False):
    torch.manual_seed(42)
    model = Qwen4MoeForCausalLM(tiny()).eval().bfloat16()
    path.mkdir(parents=True, exist_ok=False)
    checkpoint(path, model, fp8=fp8)
    text = model.config.to_dict()
    text.update(
        model_type="qwen4_exp_text",
        dtype="bfloat16",
        mamba_ssm_dtype="float32",
        split_ngram_parts=8,
        layer_types=["linear_attention"] * 3 + ["full_attention"],
    )
    from tools.qwen4.prepare_checkpoint import prepare_config

    config = {
        "architectures": ["Qwen4ExpForConditionalGeneration"],
        "model_type": "qwen4_exp",
        "language_model_only": True,
        "text_config": text,
        "dtype": "bfloat16",
        "eos_token_id": 2,
    }
    if fp8:
        config["quantization_config"] = {
            "quant_method": "fp8",
            "weight_block_size": [128, 128],
        }
    prepare_config(config)
    (path / "config.json").write_text(json.dumps(config, indent=2))
    cases = []
    shared = [*range(3, 128), 2, 90, 2]
    prompts = (
        [8, 2, 11, 12, 13],
        [7],
        list(range(3, 134)),
        # Branches from one 128-token chunk that has EOS in the n-gram window at its end.
        [*shared, 2, 44, 45],
        [*shared, 91, 92, 93, 94, 95],
        # Whole chunks, and a prompt whose decode crosses a chunk boundary.
        [*shared, *shared],
        [*shared, *range(200, 326)],
        list(range(100, 400)),
    )
    for prompt in prompts:
        ids = torch.tensor([prompt])
        for _ in range(4):
            y = model(ids, use_cache=False).logits[:, -1]
            ids = torch.cat((ids, y.argmax(-1, keepdim=True)), dim=1)
        cases.append({"input_ids": prompt, "output_ids": ids[0, -4:].tolist()})
    (path / "golden.json").write_text(json.dumps(cases, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--fp8", action="store_true")
    args = parser.parse_args()
    generate(args.path, fp8=args.fp8)
