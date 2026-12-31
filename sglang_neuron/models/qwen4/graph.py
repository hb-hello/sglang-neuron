# SPDX-License-Identifier: Apache-2.0
"""Single-request graph shared by prefill and decode. No page sharing or request interleaving."""

import torch

from sglang_neuron.mem_cache.kv_cache import KVSpec

from .model import Qwen4
from .weights import Checkpoint


class Graph(Qwen4):
    def __init__(self, c, limit, tp=1, group=None):
        super().__init__(c, limit, tp, group)
        self.lm_head_tp_group = group
        self.layer_names = [f"layers.{i}.self_attn" for i in range(c.num_hidden_layers)]
        self.sliding_windows = [None] * len(self.layers)
        self.state_families = [
            "gdn" if layer.linear_attn else None for layer in self.layers
        ]

    def get_kv_spec(self):
        # The fixed batch-one graph owns its entire window. SGLang still tracks token capacity.
        return KVSpec(layers=[])

    def bind_kv_cache(self, kv_caches):
        if kv_caches:
            raise ValueError("Qwen4 uses a single contiguous KV window")

    def load_weights(self, checkpoint_path, device):
        rank = (
            self.lm_head_tp_group.rank_in_group
            if self.lm_head_tp_group is not None
            else 0
        )
        Checkpoint(checkpoint_path).load(self, rank, device)
        self.allocate_state()

    def allocate_state(self):
        context, layers = self.initial_state()
        self.register_buffer("history", context, persistent=False)
        for layer, (a, b, ple) in zip(self.layers, layers):
            layer.register_buffer("first", a, persistent=False)
            layer.register_buffer("second", b, persistent=False)
            layer.register_buffer("ple_tail", ple, persistent=False)

    @torch.no_grad()
    def forward(self, input_ids, positions, attn_metadata, sampling_positions, rank):
        if sampling_positions.numel() != 1:
            raise ValueError("Qwen4 requires one active request")
        reset = positions[0] == 0
        c = self.config
        eos = c.eos_token_id
        history = torch.where(
            reset, eos[0] if isinstance(eos, list) else eos, self.history
        )
        layers = []
        for layer in self.layers:
            a, b, ple = layer.first, layer.second, layer.ple_tail
            # Attention overwrites each visible row before reading it. Reset recurrent memories explicitly.
            if layer.linear_attn is not None:
                a, b = torch.where(reset, 0, a), torch.where(reset, 0, b)
            if ple is not None:
                ple = torch.where(reset, 0, ple)
            layers.append((a, b, ple))
        sample = sampling_positions.long()
        logits, (history, updates) = super().forward(
            input_ids, positions, sample + 1, (history, layers), rank.long(), sample
        )
        self.history.copy_(history)
        for layer, (a, b, ple) in zip(self.layers, updates):
            layer.first.copy_(a)
            layer.second.copy_(b)
            if ple is not None:
                layer.ple_tail.copy_(ple)
        return logits
