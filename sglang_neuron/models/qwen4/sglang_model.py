# SPDX-License-Identifier: Apache-2.0
"""Experimental Qwen4 MoE host for SGLang-Neuron. Text only, BF16, greedy."""

import copy

import torch

from sglang_neuron import sampling, sglang_tree
from sglang_neuron.backend import envs, stack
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
from .state import state_spec
from .state_pool import state_pool_class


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
        self.state_spec = state_spec(text, self.tp_size)
        self.state_pool_class = state_pool_class(text, self.tp_size)

    @property
    def runtime_class(self):
        from .runtime import Qwen4Runtime

        return Qwen4Runtime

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
            get_memory().enable_hierarchical_cache
            or model_phase() != "all"
            or pc.pp_size != 1
            or sglang_tree.attention_dp_size(pc) != 1
            or sampling.sampler_mode() != "greedy"
        ):
            raise ValueError(
                "Qwen4 requires aggregated serving, TP only, greedy sampling and no hierarchical cache"
            )
        if not self.limit or not 0 < self.limit <= 2048:
            raise ValueError("set --context-length to at most 2048")
        # The state pool checks the chunk against SGLang's recurrent cache chunk when it has a radix tree.
        chunk, page = get_schedule().chunked_prefill_size, get_schedule().page_size
        if not 0 < int(chunk or 0) <= self.limit or chunk % page:
            raise ValueError(
                f"Qwen4 needs a prefill chunk of whole {page}-token KV pages, no larger than the context"
            )

    def neuron_compiler_args(self, phase, default_args):
        args = super().neuron_compiler_args(phase, default_args)
        return expert_compiler_args(args, self.hf_config)

    def configure_kv_cache(self, configurator, *, pre_model_load_memory):
        from .kv_pool import configure_kv_cache

        return configure_kv_cache(
            configurator, self.hf_config, pre_model_load_memory=pre_model_load_memory
        )

    def bind_kv_cache(self, pool):
        from sglang_neuron.backend import executor_cache

        # SGLang's hybrid pool addresses attention layers by their global IDs.
        attention = [
            i for i, layer in enumerate(self.model_graph.layers) if layer.self_attn
        ]
        caches = {
            spec.name: pool.get_kv_buffer(i)
            for i, spec in zip(attention, self.kv_spec.layers, strict=True)
        }
        self.model_graph.bind_pools(caches, pool.mamba_pool.tensors)
        executor_cache.invalidate()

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
