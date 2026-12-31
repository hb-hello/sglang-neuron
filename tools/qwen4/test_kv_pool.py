# SPDX-License-Identifier: Apache-2.0
"""SGLang's token accounting for Qwen4. Skipped unless SGLang is installed and the process is in CPU mode:

SGLANG_PLATFORM=neuron SGLANG_NEURON_CPU_MODE=1 TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -m pytest -q tools/qwen4/test_kv_pool.py
"""

import dataclasses
import functools
import os
from types import SimpleNamespace

import pytest

pytest.importorskip("sglang")
if os.environ.get("SGLANG_NEURON_CPU_MODE") != "1":
    pytest.skip("requires SGLANG_NEURON_CPU_MODE=1", allow_module_level=True)

import torch
from sglang.srt.mem_cache import kv_cache_configurator as upstream

from sglang_neuron.mem_cache.allocator import (
    NeuronPagedTokenToKVPoolAllocator,
    page_zeroer,
)
from sglang_neuron.models.qwen4 import kv_pool

PAGE = 128


@pytest.fixture
def configurator(monkeypatch):
    """SGLang's configurator with placeholder fields. Its launch-wide context is stubbed."""
    cls = upstream.KVCacheConfigurator
    monkeypatch.setattr(cls, "__post_init__", lambda self: None)
    monkeypatch.setattr(cls, "pool_page_size", PAGE)
    fields = {f.name: object() for f in dataclasses.fields(cls) if f.init}
    return cls(**{**fields, "device": "cpu"})


def build(configurator, tokens):
    fields = {
        f.name: getattr(configurator, f.name)
        for f in dataclasses.fields(configurator)
        if f.init
    }
    return kv_pool.Qwen4Configurator(**fields)._build_hybrid_linear_kv_pool(
        max_total_num_tokens=tokens, req_to_token_pool=None, state_pool=None
    )


@pytest.mark.parametrize("tokens", [PAGE, 4096, 2**20])
def test_buffers_do_not_grow_with_capacity(configurator, tokens):
    pool = build(configurator, tokens)
    # _model_kv_pools accepts only the platform's pool kind.
    assert isinstance(pool, kv_pool.NeuronMHATokenToKVPoolKind)
    assert pool.size == tokens and pool.page_size == PAGE
    assert pool.num_blocks == tokens // PAGE + 1
    buffers = pool.k_buffer + pool.v_buffer
    assert [tuple(b.shape) for b in buffers] == [(1, 1, PAGE, 1)] * 2
    assert all(b.device.type == "cpu" for b in buffers)


def test_page_accounting(configurator):
    pages = 4
    pool = build(configurator, pages * PAGE)
    # Pages past the placeholder block have no storage to zero when they are freed.
    assert page_zeroer(pool) is None
    allocator = NeuronPagedTokenToKVPoolAllocator(
        pages * PAGE,
        page_size=PAGE,
        dtype=torch.bfloat16,
        device="cpu",
        kvcache=pool,
        need_sort=False,
    )
    for _ in range(2):
        assert allocator.available_size() == pages * PAGE
        slots = allocator.alloc(pages * PAGE)
        # Page zero is SGLang's padding page.
        assert sorted(slots.tolist()) == list(range(PAGE, (pages + 1) * PAGE))
        assert allocator.available_size() == 0 and allocator.alloc(PAGE) is None
        allocator.free(slots)
        allocator.merge_and_sort_free()
    assert not any(b.any() for b in pool.k_buffer + pool.v_buffer)


def test_configure_bypasses_the_hook(configurator, monkeypatch):
    calls = []

    def original(self, *, pre_model_load_memory):
        calls.append((self, pre_model_load_memory))
        return self._build_hybrid_linear_kv_pool(max_total_num_tokens=4096)

    @functools.wraps(original)
    def hooked(self, **kwargs):
        raise AssertionError("the hooked configure calls the model again")

    monkeypatch.setattr(upstream.KVCacheConfigurator, "configure", hooked)
    before = {
        f.name: getattr(configurator, f.name)
        for f in dataclasses.fields(configurator)
        if f.init
    }
    result = kv_pool.configure_kv_cache(configurator, pre_model_load_memory=7)
    assert isinstance(result, kv_pool.Qwen4AccountingPool)
    [(used, memory)] = calls
    assert type(used) is kv_pool.Qwen4Configurator and memory == 7
    # The copy sees the launch's own objects, and SGLang's configurator is unchanged.
    assert type(configurator) is upstream.KVCacheConfigurator
    for name, value in before.items():
        assert getattr(used, name) is value and getattr(configurator, name) is value


def test_upstream_dispatch(configurator, monkeypatch):
    """SGLang's pool builder must still reach the private method Qwen4Configurator overrides."""
    cls = upstream.KVCacheConfigurator
    monkeypatch.setattr(cls, "_build_mtp_kv_shard_pool", lambda self, **_: None)
    monkeypatch.setattr(cls, "_page_major_enabled", lambda self: False)
    launch = SimpleNamespace(kernel=SimpleNamespace(attention_backend="neuron"))
    monkeypatch.setattr(upstream, "get_exec", lambda: launch)
    fields = {
        f.name: getattr(configurator, f.name) for f in dataclasses.fields(cls) if f.init
    }
    fields.update(
        is_hybrid_swa=False,
        use_mla_backend=False,
        kv_cache_dtype=torch.bfloat16,
        kv_cache_dtype_str="bf16",
        model=None,
        model_config=SimpleNamespace(hf_config=SimpleNamespace(architectures=[])),
    )
    qwen4 = kv_pool.Qwen4Configurator(**fields)
    qwen4.mambaish_config = object()
    pool = qwen4._build_token_to_kv_pool(
        sizes=SimpleNamespace(max_total_num_tokens=4096),
        is_dsa_model=False,
        is_dsv4_model=False,
        req_to_token_pool=None,
    )
    assert isinstance(pool, kv_pool.Qwen4AccountingPool) and pool.size == 4096
