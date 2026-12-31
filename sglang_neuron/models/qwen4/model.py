# SPDX-License-Identifier: Apache-2.0
"""Qwen4 text graph with one resident sequence. The serving adapter resets state at position zero."""

import copy

import torch
import torch.nn.functional as F
from torch import nn

from .checkpoint_format import row_scaled, scale_step
from .layers import (
    Attention,
    DeltaNet,
    Mixer,
    Norm,
    convolve,
    decode_blocks,
    decode_e4m3,
    linear,
)
from .ngram import build_ngram_layout
from .ngram_device import (
    DeviceNGramConsts,
    ngram_ids_from_windows,
    windows_from_context,
)


def stores_fp8(c):
    """Whether the PLE table and routed experts keep their FP8 codes. Compute is always BF16."""
    return getattr(c, "neuron_checkpoint_format", None) == "fp8"


def reduce_shards(group, x):
    if group is None:
        return x
    if isinstance(group, torch.distributed.ProcessGroup):
        # Standalone compilation uses a single fake process with a real TP mesh.
        from torch.distributed._functional_collectives import all_reduce as reduce_pg

        return reduce_pg(x, "sum", group)
    from sglang_neuron.parallel.collectives import all_reduce

    return all_reduce(group, x)


class Experts(nn.Module):
    """Shard the intermediate axis of every expert. All ranks use the same top-k."""

    def __init__(self, c, tp):
        super().__init__()
        h, e, i = c.hidden_size, c.num_experts, c.moe_intermediate_size // tp
        self.fp8 = stores_fp8(c)
        self.row_scaled = row_scaled(c)

        def weight(*shape, dtype=None):
            return nn.Parameter(torch.empty(shape, dtype=dtype), requires_grad=False)

        if self.fp8:
            self.gate_up_proj = weight(e, 2 * i, h, dtype=torch.uint8)
            # Store down transposed, as wide rows. Decoding [hidden, i] matrices, or transposing them
            # back before the product, stalls the Neuron compiler's scheduler.
            self.down_proj = weight(e, i, h, dtype=torch.uint8)
            if self.row_scaled:
                self.gate_up_scale = weight(e, 2 * i, 1, dtype=torch.float32)
                self.down_scale = weight(e, 1, h, dtype=torch.float32)
                return
            rows, cols = i // scale_step(i), h // scale_step(h)
            self.gate_up_scale = weight(e, 2 * rows, cols, dtype=torch.float32)
            self.down_scale = weight(e, rows, cols, dtype=torch.float32)
        else:
            self.gate_up_proj = weight(e, 2 * i, h)
            self.down_proj = weight(e, h, i)

    def _apply(self, fn, recurse=True):
        # A module-wide BF16 cast must not round the FP32 scales. Moves between devices still apply.
        def keep_dtype(t):
            out = fn(t)
            return out if out.dtype == t.dtype else t.to(out.device)

        return super()._apply(keep_dtype if self.fp8 else fn, recurse)

    def select(self, name, rows, dtype):
        """Gather experts, then expand only those from FP8. FP8 down weights are transposed."""
        packed = getattr(self, name + "_proj").index_select(0, rows)
        if self.fp8:
            scale = getattr(self, name + "_scale").index_select(0, rows)
            packed = decode_blocks(packed, scale).to(dtype)
        return packed

    def forward(self, x, ids, weights):
        # Limit the temporary gather to 16 tokens regardless of prompt length.
        outputs = []
        for chunk, indices, scores in zip(
            x.split(16), ids.split(16), weights.split(16)
        ):
            rows = indices.flatten()
            tokens = chunk.repeat_interleave(ids.size(1), 0)
            packed = self.select("gate_up", rows, x.dtype)
            gate, up = torch.bmm(packed, tokens.unsqueeze(-1)).chunk(2, 1)
            down = self.select("down", rows, x.dtype)
            hidden = F.silu(gate) * up
            if self.fp8:
                out = torch.bmm(hidden.transpose(1, 2), down)
            else:
                out = torch.bmm(down, hidden)
            outputs.append(
                (out.reshape(*indices.shape, -1) * scores.unsqueeze(-1)).sum(1)
            )
        return torch.cat(outputs)


class MoE(nn.Module):
    def __init__(self, c, tp, group):
        super().__init__()
        self.group, self.k = group, c.num_experts_per_tok
        self.normalize = getattr(c, "norm_topk_prob", True)
        h, i = c.hidden_size, c.shared_expert_intermediate_size
        self.experts = Experts(c, tp)
        self.gate = linear(h, c.num_experts)
        self.shared_expert_gate = linear(h, 1)
        self.shared_expert = nn.ModuleDict(
            {
                "gate_proj": linear(h, i),
                "up_proj": linear(h, i),
                "down_proj": linear(i, h),
            }
        )

    def forward(self, x):
        weights, ids = self.gate(x).float().softmax(-1).topk(self.k)
        if self.normalize:
            weights = weights / weights.sum(-1, keepdim=True)
        routed = self.experts(x, ids, weights.to(x.dtype))
        shared = self.shared_expert
        out = shared.down_proj(F.silu(shared.gate_proj(x)) * shared.up_proj(x))
        return (
            reduce_shards(self.group, routed)
            + self.shared_expert_gate(x).sigmoid() * out
        )


class PLE(nn.Module):
    def __init__(self, c, index, tp, group):
        super().__init__()
        eos = c.eos_token_id
        self.layout = build_ngram_layout(
            c.vocab_size,
            c.ngram_size,
            c.heads_per_ngram,
            c.ngram_vocab_size_base,
            c.make_ngram_vocab_size_divisible_by,
            eos[0] if isinstance(eos, list) else eos,
            index,
            getattr(c, "seed", 1234),
        )
        if self.layout.padded_vocab_size % tp:
            raise ValueError("PLE table must divide evenly over TP")
        self.group, self.tp = group, tp
        self.rows = self.layout.padded_vocab_size // tp
        h, n, p = c.hidden_size, c.hc_count, c.ple_embed_dim
        self.h = h
        self.ple_embedding = nn.ModuleDict(
            {"ngram_embedding": nn.Embedding(self.rows, p // self.layout.num_heads)}
        )
        self.fp8 = stores_fp8(c)
        if self.fp8:
            # Keep the raw E4M3 codes. The loader fills the scale shared by the whole table.
            table = self.ple_embedding.ngram_embedding
            table.weight = nn.Parameter(
                torch.empty(table.weight.shape, dtype=torch.uint8), requires_grad=False
            )
            self.register_buffer(
                "ngram_scale",
                torch.full((1,), torch.nan, dtype=torch.bfloat16),
                persistent=False,
            )
        self.key_proj, self.value_proj = linear(p, n * h), linear(p, h)
        self.norm_key, self.norm_query, self.norm_conv = (
            Norm(c, h, n) for _ in range(3)
        )
        self.conv1d = nn.Conv1d(
            n * h,
            n * h,
            c.ple_conv_kernel_size,
            dilation=c.ngram_size,
            groups=n * h,
            bias=False,
        )
        constants = DeviceNGramConsts.from_layout(self.layout, device="cpu")
        # Store reciprocal bits as integers to survive module-wide BF16 casts.
        self.static, self.dynamic = {}, []
        for name, value in vars(constants).items():
            if isinstance(value, torch.Tensor):
                self.register_buffer(
                    name,
                    value.view(torch.int32) if name == "inv_p" else value,
                    persistent=False,
                )
                self.dynamic.append(name)
            else:
                self.static[name] = value

    def lookup(self, ids, rank, dtype):
        """Rows owned by this rank and zeros elsewhere. Summing over ranks gives the full lookup."""
        local = ids - rank * self.rows
        mine = (local >= 0) & (local < self.rows)
        rows = self.ple_embedding.ngram_embedding(torch.where(mine, local, 0))
        if self.fp8:
            # Decode only the gathered rows, rounding once to match a BF16 table.
            rows = (decode_e4m3(rows) * self.ngram_scale.float()).bfloat16().to(dtype)
        return (rows * mine.unsqueeze(-1)).flatten(1)

    def forward(self, x, tokens, history, context, count, rank):
        constants = DeviceNGramConsts(
            **self.static,
            **{
                k: (
                    self.inv_p.view(torch.float32) if k == "inv_p" else getattr(self, k)
                )
                for k in self.dynamic
            },
        )
        windows = windows_from_context(constants, context[None], tokens[None])
        ids = ngram_ids_from_windows(constants, windows).long()
        emb = reduce_shards(self.group, self.lookup(ids, rank, x.dtype))
        k = self.norm_key(self.key_proj(emb))
        score = (k * self.norm_query(x)).reshape(len(x), -1, self.h).sum(
            -1
        ) / self.h**0.5
        gate = (score.abs().clamp_min(1e-6).sqrt() * score.sign()).sigmoid()
        y = (gate.unsqueeze(-1) * self.value_proj(emb).unsqueeze(1)).flatten(1)
        conv, history = convolve(self.conv1d, self.norm_conv(y), history, count)
        return x + (y + conv), history


class Layer(nn.Module):
    def __init__(self, c, i, tp, group):
        super().__init__()
        self.attn_hyper_connection = Mixer(c)
        self.mlp_hyper_connection = Mixer(c)
        self.mlp = MoE(c, tp, group)
        self.ple = (
            PLE(c, c.ple_layer_ids.index(i + 1), tp, group)
            if i + 1 in c.ple_layer_ids
            else None
        )
        self.group = group
        c = copy.copy(c)
        c.linear_num_key_heads //= tp
        c.linear_num_value_heads //= tp
        c.num_attention_heads //= tp
        c.num_key_value_heads = max(1, c.num_key_value_heads // tp)
        self.linear_attn = self.self_attn = None
        if c.layer_types[i] == "linear_attention":
            self.linear_attn = DeltaNet(c)
        else:
            self.self_attn = Attention(c)

    def forward(self, streams, tokens, pos, cos, sin, count, rank, context, state):
        a, b, ple = state
        if self.ple is not None:
            streams, ple = self.ple(streams, tokens, ple, context, count, rank)
        x, weight = self.attn_hyper_connection(streams)
        if self.linear_attn is None:
            x, a, b = self.self_attn(x, pos, cos, sin, a, b, count)
        else:
            x, a, b = self.linear_attn(x, a, b, count)
        x = reduce_shards(self.group, x)
        streams = streams + (weight.unsqueeze(-1) * x.unsqueeze(1)).flatten(1)
        x, weight = self.mlp_hyper_connection(streams)
        streams = streams + (weight.unsqueeze(-1) * self.mlp(x).unsqueeze(1)).flatten(1)
        return streams, (a, b, ple)


class Qwen4(nn.Module):
    def __init__(self, c, limit=2048, tp=1, group=None):
        super().__init__()
        self.config, self.limit, self.tp = c, limit, tp
        if (
            not 0
            < limit
            <= min(
                2048,
                c.max_position_embeddings,
                c.indexer_budget + c.indexer_compress_ratio - 1,
            )
        ):
            raise ValueError("context exceeds the supported dense attention window")
        if (
            any(
                size % tp
                for size in (
                    c.linear_num_key_heads,
                    c.linear_num_value_heads,
                    c.num_attention_heads,
                    c.moe_intermediate_size,
                    c.vocab_size,
                )
            )
            or (max(c.num_key_value_heads, tp) % min(c.num_key_value_heads, tp))
            or c.num_attention_heads % c.num_key_value_heads
        ):
            raise ValueError(
                "heads, expert width and vocabulary must divide evenly over TP"
            )
        if (
            len(c.layer_types) != c.num_hidden_layers
            or c.linear_num_value_heads % c.linear_num_key_heads
        ):
            raise ValueError("invalid layer count or grouped GDN head ratio")
        if set(c.layer_types) - {
            "linear_attention",
            "indexed_attention",
            "full_attention",
        }:
            raise ValueError("unsupported Qwen4 layer type")
        if c.attention_bias or c.tie_word_embeddings or c.hidden_act != "silu":
            raise ValueError("expected bias-free attention, untied embeddings and SiLU")
        rope = c.rope_parameters
        if rope.get("rope_type", "default") != "default":
            raise ValueError("scaled rotary embeddings are unsupported")
        self.rotary = int(c.head_dim * rope.get("partial_rotary_factor", 1.0))
        if not 0 < self.rotary <= c.head_dim or self.rotary % 2:
            raise ValueError("invalid partial rotary dimension")
        self.theta = rope["rope_theta"]
        self.embed_tokens = nn.Embedding(c.vocab_size, c.hidden_size)
        self.layers = nn.ModuleList(
            Layer(c, i, tp, group) for i in range(c.num_hidden_layers)
        )
        self.hyper_connection_mixer = Mixer(c, final=True)
        self.lm_head = linear(c.hidden_size, c.vocab_size // tp)

    def initial_state(self):
        c, w = self.config, self.embed_tokens.weight
        states = []
        for layer in self.layers:
            if layer.linear_attn is None:
                shape = (
                    2 * self.limit,
                    layer.self_attn.c.num_key_value_heads,
                    c.head_dim,
                )
                a, b = w.new_zeros(shape), w.new_zeros(shape)
            else:
                a = w.new_zeros(
                    c.linear_conv_kernel_dim - 1, layer.linear_attn.conv1d.in_channels
                )
                b = w.new_zeros(
                    c.linear_num_value_heads // self.tp,
                    c.linear_key_head_dim,
                    c.linear_value_head_dim,
                    dtype=torch.float32,
                )
            ple = (
                None
                if layer.ple is None
                else w.new_zeros(
                    (c.ple_conv_kernel_size - 1) * c.ngram_size,
                    c.hc_count * c.hidden_size,
                )
            )
            states.append((a, b, ple))
        eos = c.eos_token_id
        context = w.new_full(
            (c.ngram_size - 1,),
            eos[0] if isinstance(eos, list) else eos,
            dtype=torch.int32,
        )
        return context, states

    def forward(self, tokens, positions, count, state, rank=0, sample=None):
        """One contiguous step. count excludes right padding. Return logits and the new state."""
        if tokens.ndim != 1 or len(tokens) > self.limit:
            raise ValueError("expected a single sequence within the context limit")
        tokens, positions = tokens.int(), positions.long()
        context, states = state
        x = self.embed_tokens(tokens).repeat(1, self.config.hc_count)
        freq = self.theta ** (
            -torch.arange(0, self.rotary, 2, device=x.device).float() / self.rotary
        )
        angles = positions[:, None, None].float() * freq
        cos, sin = angles.cos().to(x.dtype), angles.sin().to(x.dtype)
        new = []
        for layer, previous in zip(self.layers, states):
            x, updated = layer(
                x, tokens, positions, cos, sin, count, rank, context, previous
            )
            new.append(updated)
        context = torch.cat((context, tokens)).index_select(
            0, count + torch.arange(len(context), device=x.device)
        )
        if sample is not None:
            x = x.index_select(0, sample)
        return self.lm_head(self.hyper_connection_mixer(x)), (context, new)
