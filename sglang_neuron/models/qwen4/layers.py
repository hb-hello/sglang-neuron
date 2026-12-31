# SPDX-License-Identifier: Apache-2.0
"""Batch-one token-major [T, hidden] operations. State has a fixed shape across steps."""

import torch
import torch.nn.functional as F
from torch import nn


def linear(i, o):
    return nn.Linear(i, o, bias=False)


def rms(x, eps):
    y = x.float()
    return y * torch.rsqrt(y.square().mean(-1, keepdim=True) + eps)


class Norm(nn.Module):
    def __init__(self, c, width, groups=1):
        super().__init__()
        self.width, self.eps = width, c.rms_norm_eps
        self.weight = nn.Parameter(torch.zeros(width * groups))

    def forward(self, x):
        y = rms(x.reshape(-1, self.width), self.eps).reshape_as(x)
        return (y * (1 + self.weight.float())).to(x.dtype)


class Mixer(nn.Module):
    def __init__(self, c, final=False):
        super().__init__()
        self.n = c.hc_count
        width = self.n * c.hidden_size
        self.hc_norm = Norm(c, c.hidden_size, self.n)
        self.input_mix_weight_down = linear(width, c.hc_lowrank)
        self.input_mix_weight_up = linear(c.hc_lowrank, width)
        self.block_inject_weight = None if final else linear(width, self.n)

    def forward(self, streams):
        x = self.hc_norm(streams)
        gate = self.input_mix_weight_up(F.silu(self.input_mix_weight_down(x) / self.n))
        mixed = (gate.sigmoid() * x).reshape(len(x), self.n, -1).mean(1)
        if self.block_inject_weight is None:
            return mixed
        return mixed, 2 * (self.block_inject_weight(x) / self.n).sigmoid()


def convolve(conv, x, history, count):
    # Save the tail at the last real token, even when a prefill bucket is padded.
    seq = torch.cat((history, x))
    tail = seq.index_select(0, count + torch.arange(len(history), device=x.device))
    return F.silu(conv(seq.T.unsqueeze(0)).squeeze(0).T), tail


def _inverse_unit_lower(lower):
    """Invert I + lower by merging adjacent diagonal blocks in parallel."""
    heads, tokens, _ = lower.shape
    size = 1 << (tokens - 1).bit_length()
    if size != tokens:
        # Extend the system with independent identity rows for a short tail.
        lower = F.pad(lower, (0, size - tokens, 0, size - tokens))

    inv = lower.new_ones((heads, size, 1, 1))
    width = 1
    while width < size:
        # For [[A, 0], [C, D]], the inverse has lower left -D^-1 C A^-1.
        left, right = inv[:, ::2], inv[:, 1::2]
        pairs = size // (2 * width)
        blocks = lower.reshape(heads, pairs, 2 * width, pairs, 2 * width)
        diagonal = blocks.diagonal(dim1=1, dim2=3).permute(0, 3, 1, 2)
        cross = diagonal[:, :, width:, :width]
        bottom = torch.cat((-(right @ cross @ left), right), -1)
        top = torch.cat((left, torch.zeros_like(left)), -1)
        inv = torch.cat((top, bottom), -2)
        width *= 2
    return inv[:, 0, :tokens, :tokens]


def delta_rule(q, k, v, decay, beta, state):
    """Chunked delta rule, [heads, tokens, dim]."""
    outputs = []
    for start in range(0, q.size(1), 64):
        sl = slice(start, start + 64)
        a, b, values = q[:, sl], k[:, sl], v[:, sl]
        g, rate = decay[:, sl].cumsum(1), beta[:, sl, None]
        past = g.exp().unsqueeze(-1)
        distance = (g.unsqueeze(-1) - g.unsqueeze(-2)).tril().exp().tril()
        keys = b.transpose(1, 2)
        updates = rate * (values - past * (b @ state))
        if a.size(1) > 1:
            lower = (rate * (b @ keys) * distance).tril(-1)
            updates = _inverse_unit_lower(lower) @ updates
        outputs.append(past * (a @ state) + ((a @ keys) * distance) @ updates)
        tail = (g[:, -1:] - g).exp().unsqueeze(-1)
        state = past[:, -1:] * state + keys @ (tail * updates)
    return torch.cat(outputs, 1), state


class DeltaNet(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c = c
        h = c.hidden_size
        self.k = c.linear_num_key_heads * c.linear_key_head_dim
        self.v = c.linear_num_value_heads * c.linear_value_head_dim
        width = 2 * self.k + self.v
        self.in_proj_qkv = linear(h, width)
        self.conv1d = nn.Conv1d(
            width, width, c.linear_conv_kernel_dim, groups=width, bias=False
        )
        self.in_proj_z = linear(h, self.v)
        self.in_proj_a = linear(h, c.linear_num_value_heads)
        self.in_proj_b = linear(h, c.linear_num_value_heads)
        self.A_log = nn.Parameter(torch.zeros(c.linear_num_value_heads))
        self.dt_bias = nn.Parameter(torch.ones(c.linear_num_value_heads))
        self.norm = nn.RMSNorm(c.linear_value_head_dim, eps=c.rms_norm_eps)
        self.out_proj = linear(self.v, h)

    def forward(self, x, history, state, count):
        c = self.c
        y, history = convolve(self.conv1d, self.in_proj_qkv(x), history, count)
        q, k, v = y.split((self.k, self.k, self.v), -1)

        def heads(t):
            t = t.float().reshape(len(x), -1, c.linear_key_head_dim)
            t = t * torch.rsqrt(t.square().sum(-1, keepdim=True) + 1e-6)
            return t.transpose(0, 1).repeat_interleave(
                c.linear_num_value_heads // c.linear_num_key_heads, 0
            )

        valid = torch.arange(len(x), device=x.device) < count
        decay = -self.A_log.float().exp() * F.softplus(
            self.in_proj_a(x).float() + self.dt_bias
        )
        beta = self.in_proj_b(x).sigmoid().float()
        out, state = delta_rule(
            heads(q) / c.linear_key_head_dim**0.5,
            heads(k),
            v.float().reshape(len(x), -1, c.linear_value_head_dim).transpose(0, 1),
            decay.T * valid,
            beta.T * valid,
            state,
        )
        z = self.in_proj_z(x).reshape(len(x), -1, c.linear_value_head_dim).float()
        gate = z.sigmoid() if c.output_gate_type == "sigmoid" else F.silu(z)
        out = rms(out.transpose(0, 1), c.rms_norm_eps).to(x.dtype) * self.norm.weight
        return self.out_proj((out * gate).to(x.dtype).flatten(1)), history, state


class Attention(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c = c
        h, d = c.hidden_size, c.head_dim
        self.q_proj = linear(h, 2 * c.num_attention_heads * d)
        self.k_proj = linear(h, c.num_key_value_heads * d)
        self.v_proj = linear(h, c.num_key_value_heads * d)
        self.q_norm, self.k_norm = Norm(c, d), Norm(c, d)
        self.o_proj = linear(c.num_attention_heads * d, h)

    def forward(self, x, positions, cos, sin, keys, values, count):
        c, d = self.c, self.c.head_dim

        def rotate(t):
            a, b, rest = t.split((cos.size(-1), cos.size(-1), d - 2 * cos.size(-1)), -1)
            return torch.cat((a * cos - b * sin, b * cos + a * sin, rest), -1)

        q, gate = self.q_proj(x).reshape(len(x), -1, 2 * d).chunk(2, -1)
        q = rotate(self.q_norm(q))
        k = rotate(self.k_norm(self.k_proj(x).reshape(len(x), -1, d)))
        v = self.v_proj(x).reshape_as(k)
        # Unique scratch rows absorb padded writes (positions in a padded input may repeat).
        offsets = torch.arange(len(x), device=x.device)
        limit = keys.size(0) // 2
        slots = torch.where(offsets < count, positions, limit + offsets)
        keys = keys.index_copy(0, slots, k)
        values = values.index_copy(0, slots, v)
        repeat = c.num_attention_heads // c.num_key_value_heads
        scores = q.transpose(0, 1) @ keys.repeat_interleave(repeat, 1).permute(1, 2, 0)
        rows = torch.arange(len(keys), device=x.device)
        mask = rows > positions[:, None]
        # Zero probabilities still multiply stale NaNs. Only the contiguous prefix
        # through this step's last real token can contribute, never scratch rows.
        visible = rows < positions[0] + count
        active_values = torch.where(visible[:, None, None], values, 0)
        probs = (scores.float() / d**0.5).masked_fill(mask, -torch.inf).softmax(-1)
        out = probs.to(x.dtype) @ active_values.repeat_interleave(repeat, 1).transpose(
            0, 1
        )
        return (
            self.o_proj((out.transpose(0, 1) * gate.sigmoid()).flatten(1)),
            keys,
            values,
        )
