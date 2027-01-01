# SPDX-License-Identifier: Apache-2.0
"""Token-major [N, hidden] operations, where N covers equal-length rows of a batch.

Recurrent state and token counts have a leading batch dimension. State has a fixed shape across steps."""

import torch
import torch.nn.functional as F
from torch import nn


def linear(i, o):
    return nn.Linear(i, o, bias=False)


def rms(x, eps):
    y = x.float()
    return y * torch.rsqrt(y.square().mean(-1, keepdim=True) + eps)


def decode_e4m3(codes):
    """Exact FP32 values of E4M3FN codes held as uint8. Adapted from vllm-neuron's Qwen4 PLE.

    Trn2 reads magnitudes above 240 in its native E4M3 format as infinity, and PLE tables use them.
    Integer fields and exact powers of two avoid FP8 dtypes and bitcasts. The loader rejects NaN codes.
    """
    x = codes.to(torch.int32)
    exponent, mantissa = (x >> 3) & 15, x & 7
    normal = exponent != 0
    value = torch.where(normal, mantissa + 8, mantissa).float() * 2.0**-10
    shift = torch.where(normal, exponent, 1)
    for bit, factor in ((1, 2.0), (2, 4.0), (4, 16.0), (8, 256.0)):
        value = value * torch.where((shift & bit) != 0, factor, 1.0)
    # Multiplying by the sign keeps negative zero.
    return value * (1 - 2 * (x >> 7)).float()


def decode_blocks(codes, scale):
    """BF16 matrices from [N, rows, cols] codes and [N, row blocks, col blocks] FP32 scales.

    Trn3 uses the checkpoint blocks. Trn2 uses one scale per output row
    (per column for transposed down weights) and codes bounded to ±240.
    """
    n, rows, cols = codes.shape
    _, r, c = scale.shape
    value = codes.view(torch.float8_e4m3fn).float()
    value = value.view(n, r, rows // r, c, cols // c)
    # Round once, like the loader does when it expands the whole matrix.
    return (value * scale.view(n, r, 1, c, 1)).bfloat16().view(n, rows, cols)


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


def last(seq, length, count):
    """The ``length`` entries before each row's next token. ``seq`` is the history followed by ``count`` real tokens
    and any padding."""
    batch, width = seq.shape[:2]
    offsets = torch.arange(batch, device=seq.device)[:, None] * width + count[:, None]
    rows = offsets + torch.arange(length, device=seq.device)
    return (
        seq.flatten(0, 1).index_select(0, rows.flatten()).unflatten(0, (batch, length))
    )


def convolve(conv, x, history, count):
    # Save the tail at the last real token, even when a prefill bucket is padded.
    batch, length, width = history.shape
    seq = torch.cat((history, x.reshape(batch, -1, width)), 1)
    out = conv(seq.transpose(1, 2)).transpose(1, 2).flatten(0, 1)
    return F.silu(out), last(seq, length, count)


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
        c, batch = self.c, len(history)
        y, history = convolve(self.conv1d, self.in_proj_qkv(x), history, count)
        q, k, v = y.split((self.k, self.k, self.v), -1)

        def split(t, *dim):
            """[N, heads * dim] to [batch * heads, tokens, dim], the delta rule's independent sequences."""
            t = t.reshape(batch, len(x) // batch, -1, *dim).transpose(1, 2)
            return t.flatten(0, 1)

        def heads(t):
            t = t.float().reshape(len(x), -1, c.linear_key_head_dim)
            t = t * torch.rsqrt(t.square().sum(-1, keepdim=True) + 1e-6)
            return split(
                t.repeat_interleave(
                    c.linear_num_value_heads // c.linear_num_key_heads, 1
                ),
                c.linear_key_head_dim,
            )

        tokens = torch.arange(len(x) // batch, device=x.device)
        valid = (tokens < count[:, None]).flatten()[:, None]
        decay = -self.A_log.float().exp() * F.softplus(
            self.in_proj_a(x).float() + self.dt_bias
        )
        beta = self.in_proj_b(x).sigmoid().float()
        out, state = delta_rule(
            heads(q) / c.linear_key_head_dim**0.5,
            heads(k),
            split(v.float(), c.linear_value_head_dim),
            split(decay * valid),
            split(beta * valid),
            state.flatten(0, 1),
        )
        state = state.unflatten(0, (batch, -1))
        out = out.unflatten(0, (batch, -1)).transpose(1, 2).flatten(0, 1)
        z = self.in_proj_z(x).reshape(len(x), -1, c.linear_value_head_dim).float()
        gate = z.sigmoid() if c.output_gate_type == "sigmoid" else F.silu(z)
        out = rms(out, c.rms_norm_eps).to(x.dtype) * self.norm.weight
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

    def forward(self, x, positions, cos, sin, keys, values, count, pages):
        """Write this step's rows to the [pages, heads, page, dim] pools, then attend over each request's pages.

        ``pages`` is the [batch, context pages] page table and the pool slot of each token."""
        c, d = self.c, self.c.head_dim
        table, slots = pages
        batch, heads, page = len(table), c.num_key_value_heads, keys.size(2)

        def rotate(t):
            a, b, rest = t.split((cos.size(-1), cos.size(-1), d - 2 * cos.size(-1)), -1)
            return torch.cat((a * cos - b * sin, b * cos + a * sin, rest), -1)

        q, gate = self.q_proj(x).reshape(len(x), -1, 2 * d).chunk(2, -1)
        q = rotate(self.q_norm(q))
        k = rotate(self.k_norm(self.k_proj(x).reshape(len(x), -1, d)))
        v = self.v_proj(x).reshape_as(k)
        # Padded tokens name the reserved page 0, which no request reads.
        written = slots[:, None]
        if heads > 1:
            offset = written % page
            written = (written - offset) * heads + offset
            written = written + torch.arange(heads, device=x.device) * page
        for pool, rows in ((keys, k), (values, v)):
            pool.view(-1, d).index_copy_(0, written.flatten(), rows.reshape(-1, d))

        def read(pool):
            """[batch, query heads, context, dim]"""
            t = pool.index_select(0, table.flatten()).unflatten(0, (batch, -1))
            t = t.transpose(1, 2).flatten(2, 3)
            return t.repeat_interleave(c.num_attention_heads // heads, 1)

        scores = q.unflatten(0, (batch, -1)).transpose(1, 2) @ read(keys).mT
        rows = torch.arange(table.size(1) * page, device=x.device)
        positions = positions.view(batch, -1, 1)
        mask = rows > positions
        # Zero probabilities still multiply stale NaNs. Only the contiguous prefix
        # through this step's last real token can contribute, never unassigned pages.
        visible = rows < positions[:, 0] + count[:, None]
        active_values = torch.where(visible[:, None, :, None], read(values), 0)
        probs = (
            (scores.float() / d**0.5).masked_fill(mask[:, None], -torch.inf).softmax(-1)
        )
        out = (probs.to(x.dtype) @ active_values).transpose(1, 2).flatten(0, 1)
        return self.o_proj((out * gate.sigmoid()).flatten(1)), keys, values
