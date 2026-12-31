# SPDX-License-Identifier: Apache-2.0
"""Experimental Qwen4 MoE host for SGLang-Neuron. Text only, BF16, greedy, one request."""

import copy

import torch

from sglang_neuron import sampling, sglang_tree
from sglang_neuron.backend import envs, stack
from sglang_neuron.mem_cache.state_pool import NeuronStatePool
from sglang_neuron.mem_cache.state_spec import gdn_spec
from sglang_neuron.models.host import ModelHost
from sglang_neuron.models.phase import model_phase
from sglang_neuron.models.transformer.config import (
    check_bf16_launch,
    check_no_expert_parallel,
)
from sglang_neuron.parallel.groups import get_neuron_attn_tp_group

from .checkpoint_format import check_fp8_target, expert_compiler_args
from .graph import Graph
from .model import stores_fp8


class Qwen4MoeForConditionalGeneration(ModelHost):
    name = "Qwen4-35B-A3B"
    segmented_prefill = False
    prefill_ladder = False
    # The graph runs all attention, linear attention and gathers itself. Without this SGLang
    # wraps the platform's backend in its own linear-attention backend and decode fails.
    runs_no_sglang_attention = True

    def __init__(self, config, quant_config=None, prefix="", **kwargs):
        text = copy.copy(getattr(config, "text_config", config))
        text._name_or_path = getattr(config, "_name_or_path", "") or text._name_or_path
        text.architectures = config.architectures
        # prepare_checkpoint.py hides these fields from SGLang's pool selection.
        for key, value in list(vars(text).items()):
            if key.startswith(("neuron_ple_", "neuron_indexer_")):
                setattr(text, key.removeprefix("neuron_"), value)
        if getattr(config, "quantization_config", None) or getattr(
            text, "quantization_config", None
        ):
            raise ValueError(
                "run tools/qwen4/prepare_checkpoint.py before serving Qwen4 with BF16 compute"
            )
        super().__init__(text, quant_config, prefix, **kwargs)
        self.state_spec = gdn_spec(
            layer_ids=[
                i
                for i, kind in enumerate(text.layer_types)
                if kind == "linear_attention"
            ],
            tp_size=self.tp_size,
            num_k_heads=text.linear_num_key_heads,
            num_v_heads=text.linear_num_value_heads,
            head_k_dim=text.linear_key_head_dim,
            head_v_dim=text.linear_value_head_dim,
            conv_kernel=text.linear_conv_kernel_dim,
        )
        # SGLang's request allocator requires a matching hybrid pool. With no prefix reuse
        # the live sequence stays in the graph buffers for its entire lifetime.
        self.state_pool_class = NeuronStatePool.bind(self.state_spec)

    def check_launch(self, config):
        from sglang.srt.runtime_context import get_memory, get_model, get_schedule

        check_bf16_launch(config, self.name)
        check_no_expert_parallel(self.name)
        if stores_fp8(config) and not envs.SGLANG_NEURON_CPU_MODE:
            target = stack.get_platform_target()
            config.neuron_fp8_target = check_fp8_target(
                stack.normalize_target_family(target)
            )
        self.limit = get_model().context_length
        pc = sglang_tree.parallel_config()
        if (
            get_schedule().max_running_requests != 1
            or not get_memory().disable_radix_cache
            or model_phase() != "all"
            or pc.pp_size != 1
            or sglang_tree.attention_dp_size(pc) != 1
            or sampling.sampler_mode() != "greedy"
        ):
            raise ValueError(
                "Qwen4 requires one request, disabled radix cache, aggregated serving, TP only and greedy"
            )
        if not self.limit or not 0 < self.limit <= 2048:
            raise ValueError("set --context-length to at most 2048")

        if not 0 < int(get_schedule().chunked_prefill_size or 0) <= self.limit:
            raise ValueError(
                "Qwen4 needs a positive prefill chunk no larger than the context"
            )

    def neuron_compiler_args(self, phase, default_args):
        args = super().neuron_compiler_args(phase, default_args)
        return expert_compiler_args(args, self.hf_config)

    def configure_kv_cache(self, configurator, *, pre_model_load_memory):
        from .kv_pool import configure_kv_cache

        return configure_kv_cache(
            configurator, pre_model_load_memory=pre_model_load_memory
        )

    def build_graph(self, phase, config):
        # Use one module so the two compiled shapes bind the same state and weights.
        if not hasattr(self, "_text_graph"):
            with torch.device("meta"):
                self._text_graph = Graph(
                    config, self.limit, self.tp_size, get_neuron_attn_tp_group()
                ).bfloat16()
        return self._text_graph


class Qwen4ExpForConditionalGeneration(Qwen4MoeForConditionalGeneration):
    """Architecture name after SGLang's Qwen4 config normalization."""


EntryClass = [Qwen4MoeForConditionalGeneration, Qwen4ExpForConditionalGeneration]
