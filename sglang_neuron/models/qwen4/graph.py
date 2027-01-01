# SPDX-License-Identifier: Apache-2.0
"""Graph shared by prefill and decode over SGLang's paged KV and recurrent state slots."""

import torch

from sglang_neuron.mem_cache.kv_cache import KVSpec, LayerSpec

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
        return KVSpec(
            layers=[
                LayerSpec(name)
                for name, layer in zip(self.layer_names, self.layers)
                if layer.self_attn
            ]
        )

    def bind_pools(self, kv_caches, state):
        """{layer name: (K, V)} pages and {component: [layers, slots, *shape]} state. Steps update both in place."""
        for name, (keys, values) in kv_caches.items():
            attention = self.get_submodule(name)
            attention.register_buffer("keys", keys, persistent=False)
            attention.register_buffer("values", values, persistent=False)
        for name, tensor in state.items():
            self.register_buffer("state_" + name, tensor, persistent=False)

    def load_weights(self, checkpoint_path, device):
        rank = (
            self.lm_head_tp_group.rank_in_group
            if self.lm_head_tp_group is not None
            else 0
        )
        Checkpoint(checkpoint_path).load(self, rank, device)

    @torch.no_grad()
    def forward(
        self,
        input_ids,
        positions,
        attn_metadata,
        sampling_positions,
        rank,
        state_reads,
        state_writes,
    ):
        """One request's chunk, or one token for each request of a batch.

        ``state_writes`` holds one slot per request, followed in prefill by the slot for the chunk's snapshot.
        """
        pages = next(iter(attn_metadata.values()))
        table = pages["block_table_tensor"].clamp_min(0).long()
        batch = len(table)
        sample = sampling_positions.long()
        starts = torch.arange(batch, device=sample.device) * (len(input_ids) // batch)
        count = sample - starts + 1

        c = self.config
        eos = c.eos_token_id[0] if isinstance(c.eos_token_id, list) else c.eos_token_id

        def load(name):
            return getattr(self, "state_" + name).index_select(1, state_reads).unbind()

        def store(name, rows):
            rows = torch.stack(rows).repeat_interleave(len(state_writes) // batch, 1)
            getattr(self, "state_" + name).index_copy_(1, state_writes, rows)

        gdn = iter(zip(load("conv0"), load("temporal")))
        ple = iter(load("ple_conv")) if c.ple_layer_ids else None
        # Stored relative to EOS (state.ple_shapes).
        context = load("ple_tokens")[0] + eos if c.ple_layer_ids else None
        layers = [
            (
                *(
                    next(gdn)
                    if layer.linear_attn
                    else (layer.self_attn.keys, layer.self_attn.values)
                ),
                next(ple) if layer.ple else None,
            )
            for layer in self.layers
        ]
        logits, (context, layers) = super().forward(
            input_ids,
            positions,
            count,
            (context, layers),
            (table, pages["slot_mapping"].long()),
            rank.long(),
            sample,
        )
        recurrent = [s for layer, s in zip(self.layers, layers) if layer.linear_attn]
        store("conv0", [a for a, _, _ in recurrent])
        store("temporal", [b for _, b, _ in recurrent])
        if c.ple_layer_ids:
            store("ple_tokens", [context - eos])
            store("ple_conv", [tail for _, _, tail in layers if tail is not None])
        return logits
