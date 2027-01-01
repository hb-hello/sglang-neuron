# SPDX-License-Identifier: Apache-2.0
"""Shapes of the recurrent state one request holds: GDN on the shared framework, plus Qwen4's PLE history."""

import dataclasses
from math import prod

import torch

from sglang_neuron.mem_cache.state_spec import gdn_spec


def state_spec(c, tp):
    """The GDN state of one rank, stored in the graph's [heads, key, value] and [window, channels] order."""
    spec = gdn_spec(
        layer_ids=[
            i for i, kind in enumerate(c.layer_types) if kind == "linear_attention"
        ],
        tp_size=tp,
        num_k_heads=c.linear_num_key_heads,
        num_v_heads=c.linear_num_value_heads,
        head_k_dim=c.linear_key_head_dim,
        head_v_dim=c.linear_value_head_dim,
        conv_kernel=c.linear_conv_kernel_dim,
    )
    temporal, conv = spec.components
    heads, value, key = temporal.logical_shape
    return dataclasses.replace(
        spec,
        components=(
            dataclasses.replace(temporal, physical_shape=(heads, key, value)),
            dataclasses.replace(conv, physical_shape=conv.logical_shape[::-1]),
        ),
    )


def ple_shapes(c):
    """{name: (layers, per-slot shape, dtype)}. Every PLE layer reads the same preceding tokens.

    Tokens are stored relative to EOS, so a slot SGLang cleared to zero holds EOS for each missing token.
    """
    if not c.ple_layer_ids:
        return {}
    window = (c.ple_conv_kernel_size - 1) * c.ngram_size
    return {
        "ple_tokens": (1, (c.ngram_size - 1,), torch.int32),
        "ple_conv": (
            len(c.ple_layer_ids),
            (window, c.hc_count * c.hidden_size),
            torch.bfloat16,
        ),
    }


def ple_slot_bytes(c):
    return sum(
        n * prod(shape) * dtype.itemsize for n, shape, dtype in ple_shapes(c).values()
    )
