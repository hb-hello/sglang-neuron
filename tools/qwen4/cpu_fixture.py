# SPDX-License-Identifier: Apache-2.0
"""A miniature Qwen4 configuration and checkpoint writer for the CPU tests."""

from transformers import Qwen4MoeTextConfig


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
