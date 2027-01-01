# SPDX-License-Identifier: Apache-2.0
"""Qwen4's SGLang pools and state slots. Skipped unless SGLang is installed and the process is in CPU mode:

SGLANG_PLATFORM=neuron SGLANG_NEURON_CPU_MODE=1 TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -m pytest -q tools/qwen4/tests/test_state_pool.py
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

from sglang_neuron.mem_cache import state_pool as framework
from sglang_neuron.models.qwen4 import kv_pool, runtime
from sglang_neuron.models.qwen4.state import ple_slot_bytes
from sglang_neuron.models.qwen4.state_pool import state_pool_class
from tools.kernels.qwen4_compile import configuration


def test_ple_shares_gdn_slots(monkeypatch):
    settings = framework.RadixSettings(
        disabled=False,
        extra_buffer=True,
        chunk_keyed=True,
        page=128,
        chunk=128,
        cache_chunk=128,
    )
    monkeypatch.setattr(framework, "radix_settings", lambda: settings)
    c = configuration(SimpleNamespace(config=None, layers=4))
    cls = state_pool_class(c, 8)
    params = SimpleNamespace(
        shape=SimpleNamespace(temporal=(4, 128, 128), conv=[(1024, 3)]),
        dtype=SimpleNamespace(temporal=torch.float32, conv=torch.bfloat16),
    )
    pool = cls(
        size=3,
        spec_state_size=0,
        cache_params=params,
        mamba_layer_ids=[0, 1, 2],
        device="cpu",
    )
    tensors = pool.tensors
    assert tensors["ple_tokens"].shape == (1, 5, 2)
    assert tensors["ple_conv"].shape == (1, 5, 9, 8192)

    # SGLang charges the GDN bytes itself and Qwen4 adds the PLE bytes.
    slot = cls.spec.slot_bytes() + ple_slot_bytes(c)
    assert pool.get_kv_size_bytes() == slot * pool.physical_slots
    assert pool.mem_usage == slot * pool.physical_slots / 2**30

    for slot in (1, 2, 3):
        for t in tensors.values():
            t[:, slot] = slot
    pool.copy_from(torch.tensor([1]), torch.tensor([3]))
    pool.clear_slots(torch.tensor([2]))
    for t in tensors.values():
        # Slot 0 pads reads, and the last slot absorbs padded writes.
        assert [t[:, slot].unique().tolist() for slot in range(4)] == [
            [0],
            [1],
            [0],
            [1],
        ]


def test_configure_charges_ple(monkeypatch):
    """The hooked configure calls the model again, and SGLang's own configurator must stay unchanged."""
    cls = upstream.KVCacheConfigurator

    def original(self, *, pre_model_load_memory):
        return self, pre_model_load_memory

    @functools.wraps(original)
    def hooked(self, **kwargs):
        raise AssertionError("the hooked configure calls the model again")

    monkeypatch.setattr(cls, "__post_init__", lambda self: None)
    monkeypatch.setattr(cls, "configure", hooked)
    fields = {f.name: object() for f in dataclasses.fields(cls) if f.init}
    configurator = cls(**{**fields, "extra_mamba_cache_bytes_per_req": 5})
    c = configuration(SimpleNamespace(config=None, layers=4))
    used, memory = kv_pool.configure_kv_cache(configurator, c, pre_model_load_memory=7)
    assert type(used) is kv_pool.Qwen4Configurator and memory == 7
    assert used.extra_mamba_cache_bytes_per_req == 5 + ple_slot_bytes(c)
    assert configurator.extra_mamba_cache_bytes_per_req == 5
    assert used._hybrid_full_attention_pool_class() is kv_pool.Qwen4KVPool


@pytest.mark.parametrize("phase", ["prefill", "decode"])
def test_steps_use_request_slots(monkeypatch, phase):
    """Each step reads and writes its requests' slots, and a warm-up afterwards touches none of them."""
    base, prefill = runtime.NeuronModelRuntime, phase == "prefill"
    md = SimpleNamespace(is_prefill=prefill, batch_size=1 if prefill else 2)

    def step(self, fb, *_):
        return self.build_model_inputs(md, None, 4)

    monkeypatch.setattr(base, "build_model_inputs", lambda *_, **__: {})
    monkeypatch.setattr(base, "run_" + phase, step)
    monkeypatch.setattr(runtime, "track_slot_of", lambda fb, sink, size: 6)
    model = object.__new__(runtime.Qwen4Runtime)
    slots = torch.tensor([0, 5, 3])  # by request
    model.model_runner = SimpleNamespace(
        req_to_token_pool=SimpleNamespace(
            mamba_pool=SimpleNamespace(sink_slot=9, size=8),
            get_mamba_indices=lambda requests: slots[requests],
        )
    )
    fb = SimpleNamespace(req_pool_indices=torch.tensor([2, 1])[: md.batch_size])
    out = getattr(model, "run_" + phase)(fb)
    reads, writes = ([3], [3, 6]) if prefill else ([3, 5, 0, 0], [3, 5, 9, 9])
    assert out["state_reads"].tolist() == reads
    assert out["state_writes"].tolist() == writes

    md.batch_size = 1
    idle = model.build_model_inputs(md, None, 4)
    assert set(idle["state_reads"].tolist()) == {0}
    assert set(idle["state_writes"].tolist()) == {9}
