# SPDX-License-Identifier: Apache-2.0
"""SGLang's recurrent state slots for Qwen4."""

from typing import ClassVar

import torch

from sglang_neuron.mem_cache.state_ops import CompiledStateOps
from sglang_neuron.mem_cache.state_pool import NeuronStatePool

from .state import ple_shapes, state_spec


class Qwen4StatePool(NeuronStatePool):
    """PLE history shares the GDN slots, so each clear, copy and eviction of a slot covers both."""

    ple: ClassVar[dict] = {}

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        extra = {
            name: torch.zeros(
                (layers, self.physical_slots, *shape), dtype=dtype, device=self.device
            )
            for name, (layers, shape, dtype) in self.ple.items()
        }
        self.ops.warm(extra)
        self.tensors.update(extra)
        self.mem_usage = self.get_kv_size_bytes() / (1 << 30)

    def get_cpu_copy(self, indices):
        raise NotImplementedError("Qwen4 keeps no host copies of its PLE state")


def state_pool_class(c, tp):
    pool = Qwen4StatePool.bind(
        state_spec(c, tp), CompiledStateOps(), name="Qwen4StatePool_gdn"
    )
    pool.ple = ple_shapes(c)
    return pool
