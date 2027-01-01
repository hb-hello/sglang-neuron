# SPDX-License-Identifier: Apache-2.0
"""KV pages and state slots for a Qwen4 graph outside SGLang, in the layout of its serving pools."""

import torch

from sglang_neuron.models.qwen4.state import ple_shapes, state_spec


def allocate(graph, slots, pages, page=128, dtype=torch.bfloat16, device="cpu"):
    """Bind zeroed pools and return the state tensors. Page 0, slot 0 and the last slot absorb padding."""
    c = graph.config
    shape = (pages + 1, max(1, c.num_key_value_heads // graph.tp), page, c.head_dim)
    spec = state_spec(c, graph.tp)
    shapes = {
        part.name: (spec.num_layers, part.shape, getattr(torch, part.dtype))
        for part in spec.components
    }
    shapes.update(ple_shapes(c))

    def zeros(shape, kind):
        return torch.zeros(
            shape, dtype=dtype if kind == torch.bfloat16 else kind, device=device
        )

    state = {
        name: zeros((layers, slots + 2, *shape), kind)
        for name, (layers, shape, kind) in shapes.items()
    }
    graph.bind_pools(
        {
            layer.name: [zeros(shape, torch.bfloat16) for _ in range(2)]
            for layer in graph.get_kv_spec().layers
        },
        state,
    )
    return state
