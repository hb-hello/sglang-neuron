# SPDX-License-Identifier: Apache-2.0
"""Build a decode batch's recurrent-state tracking mask without pinned memory.

With the extra buffer (``--mamba-radix-cache-strategy extra_buffer``), ``ScheduleBatch.prepare_for_decode`` pins the
mask unconditionally, while the batch's other tensors ask ``is_pin_memory_available`` first. On this platform the batch
lives on the host, so the pin gains nothing, and without a Neuron device (CPU mode) the pinned-allocator lookup raises.
The method is rebuilt from upstream's source with the pin removed.

Target md5-pinned against upstream SGLang 43881a7: ``ScheduleBatch.prepare_for_decode``.

Upstream: SGLang could ask is_pin_memory_available() here too; the module then goes away."""

from __future__ import annotations

_MODULE = "sglang.srt.managers.schedule_batch"
_QUALNAME = "ScheduleBatch.prepare_for_decode"
TARGET = f"{_MODULE}.{_QUALNAME}"
_TARGET_MD5 = "dec3f5fd9134b03d7edf6b5876db3b49"
UPSTREAM_PIN = "track_mask_cpu.pin_memory().to("
NEURON_PIN = "track_mask_cpu.to("


def prepare_for_decode():
    """Upstream's ScheduleBatch.prepare_for_decode, rebuilt with its tracking mask left unpinned."""
    from sglang_neuron.sglang_patches import source_guard

    original = source_guard.resolve(_MODULE, _QUALNAME)
    source_guard.check(original, _TARGET_MD5, TARGET, __name__)
    return source_guard.with_substitutions(original, [(UPSTREAM_PIN, NEURON_PIN)])


def register(registry, replace) -> None:
    registry.register(TARGET, prepare_for_decode(), replace)
