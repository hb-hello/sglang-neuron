# SPDX-License-Identifier: Apache-2.0
"""SGLang's token accounting for Qwen4, whose graph owns its KV window and recurrent state."""

import dataclasses
import inspect

import torch
from sglang.srt.mem_cache.kv_cache_configurator import KVCacheConfigurator

from sglang_neuron.mem_cache.memory_pool import NeuronMHATokenToKVPoolKind


class Qwen4AccountingPool(NeuronMHATokenToKVPoolKind):
    """Counts tokens over one placeholder block on the host. Nothing reads or writes its buffers."""

    # Its pages hold no KV, so the allocator has nothing to zero.
    zero_policy = None

    def _create_buffers(self):
        k_shape, v_shape = self.get_kv_buffer_shape()
        self.k_buffer = [torch.zeros((1, *k_shape[1:]), dtype=self.store_dtype)]
        self.v_buffer = [torch.zeros((1, *v_shape[1:]), dtype=self.store_dtype)]


class Qwen4Configurator(KVCacheConfigurator):
    """SGLang's configuration with the accounting pool in place of its hybrid KV pool."""

    __slots__ = ()

    def _build_hybrid_linear_kv_pool(self, *, max_total_num_tokens, **_):
        return Qwen4AccountingPool(
            max_total_num_tokens,
            page_size=self.pool_page_size,
            dtype=torch.bfloat16,
            head_num=1,
            head_dim=1,
            layer_num=1,
            device=self.device,
            enable_memory_saver=False,
            start_layer=0,
            end_layer=0,
        )


def configure_kv_cache(configurator, *, pre_model_load_memory):
    fields = {
        f.name: getattr(configurator, f.name)
        for f in dataclasses.fields(configurator)
        if f.init
    }
    # The hooked configure would call back into the model's configure_kv_cache.
    configure = inspect.unwrap(KVCacheConfigurator.configure)
    return configure(
        Qwen4Configurator(**fields), pre_model_load_memory=pre_model_load_memory
    )
