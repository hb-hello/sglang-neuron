# SPDX-License-Identifier: Apache-2.0
"""SGLang's hybrid pool over Neuron KV pages, with PLE history charged to each state slot."""

import dataclasses
import inspect

from sglang.srt.mem_cache.kv_cache_configurator import KVCacheConfigurator

from sglang_neuron.mem_cache.memory_pool import NeuronMHATokenToKVPoolKind

from .state import ple_slot_bytes


class Qwen4KVPool(NeuronMHATokenToKVPoolKind):
    def get_kv_size_bytes(self):
        # SGLang's hybrid pool reads K and V bytes separately.
        total = super().get_kv_size_bytes()
        return total // 2, total // 2


class Qwen4Configurator(KVCacheConfigurator):
    __slots__ = ()

    def _hybrid_full_attention_pool_class(self, **_):
        return Qwen4KVPool


def configure_kv_cache(configurator, config, *, pre_model_load_memory):
    fields = {
        f.name: getattr(configurator, f.name)
        for f in dataclasses.fields(configurator)
        if f.init
    }
    # SGLang sizes state slots from the GDN shapes alone.
    fields["extra_mamba_cache_bytes_per_req"] += ple_slot_bytes(config)
    # The hooked configure would call back into the model's configure_kv_cache.
    configure = inspect.unwrap(KVCacheConfigurator.configure)
    return configure(
        Qwen4Configurator(**fields), pre_model_load_memory=pre_model_load_memory
    )
