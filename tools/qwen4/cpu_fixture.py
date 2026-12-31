# SPDX-License-Identifier: Apache-2.0
"""Create a tiny BF16 checkpoint and reference token IDs for the SGLang CPU server."""

import argparse
import json
from pathlib import Path

import torch
from transformers import Qwen4MoeForCausalLM, Qwen4MoeTextConfig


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


def checkpoint(path, ref):
    from safetensors.torch import save_file

    weights = {}
    for name, value in ref.state_dict().items():
        if name.startswith("model."):
            name = "model.language_model." + name[6:]
        if name.endswith("ngram_embedding.weight"):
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
    save_file(weights, path / "model.safetensors")


@torch.no_grad()
def generate(path):
    torch.manual_seed(42)
    model = Qwen4MoeForCausalLM(tiny()).eval().bfloat16()
    path.mkdir(parents=True, exist_ok=False)
    checkpoint(path, model)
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
    prepare_config(config)
    (path / "config.json").write_text(json.dumps(config, indent=2))
    cases = []
    for prompt in ([8, 2, 11, 12, 13], [7], list(range(3, 134))):
        ids = torch.tensor([prompt])
        for _ in range(4):
            y = model(ids, use_cache=False).logits[:, -1]
            ids = torch.cat((ids, y.argmax(-1, keepdim=True)), dim=1)
        cases.append({"input_ids": prompt, "output_ids": ids[0, -4:].tolist()})
    (path / "golden.json").write_text(json.dumps(cases, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    generate(parser.parse_args().path)
