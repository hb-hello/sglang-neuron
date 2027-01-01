# SPDX-License-Identifier: Apache-2.0
"""Numerical regressions for attention and the gated delta rule."""

import pytest
import torch

from tools.qwen4.cpu_fixture import initial_state, pair, run


@torch.no_grad()
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_unread_kv_nan(dtype):
    """Poison unused context and scratch entries before padded prefill and decode."""
    _, model = pair(dtype)
    clean, dirty = initial_state(model), initial_state(model)
    for tokens, positions, valid in [
        ([8, 2, 11, 0, 0], [0, 1, 2, 2, 2], 3),
        ([7], [3], 1),
    ]:
        keys, values, _ = dirty[1][3]
        for pool in (keys, values):
            pool[0].fill_(torch.nan)
            pool[1, :, positions[0] :].fill_(torch.nan)
        args = torch.tensor(tokens), torch.tensor(positions), torch.tensor(valid)
        expected, clean = run(model, *args, clean)
        actual, dirty = run(model, *args, dirty)
        torch.testing.assert_close(actual[:valid], expected[:valid], atol=0, rtol=0)


@torch.no_grad()
@pytest.mark.parametrize("period", [1, 2])
def test_repetitive_prefill(period):
    ref, model = pair()
    for net in (ref, model):
        for name, param in net.named_parameters():
            if name.endswith(".A_log"):
                param.fill_(-10)  # Keep nearby keys strongly coupled.
    ids = torch.arange(128) % period + 17
    expected = ref(ids[None], use_cache=False).logits[0]
    actual, _ = run(
        model, ids, torch.arange(128), torch.tensor(128), initial_state(model)
    )
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)
    assert torch.equal(actual.argmax(-1), expected.argmax(-1))


def test_delta_rule_correlated_keys():
    from sglang_neuron.models.qwen4.layers import delta_rule

    torch.manual_seed(17)
    n = 137  # Two full chunks and an uneven tail.
    q = torch.randn(2, n, 8)
    k = torch.randn(2, 1, 8) + 0.01 * torch.randn_like(q)
    k = torch.nn.functional.normalize(k, dim=-1)
    v = torch.randn(2, n, 4)
    beta = torch.rand(2, n) * 0.4 + 0.55
    decay = -torch.rand(2, n) * 0.001
    initial = torch.randn(2, 8, 4)
    actual, state = delta_rule(q, k, v, decay, beta, initial)

    # Independent token-by-token recurrence in FP64.
    expected = []
    s = initial.double()
    for i in range(n):
        key = k[:, i : i + 1].double()
        s = decay[:, i, None, None].double().exp() * s
        update = beta[:, i, None, None] * (v[:, i : i + 1] - key @ s)
        s = s + key.transpose(1, 2) @ update
        expected.append(q[:, i : i + 1].double() @ s)
    torch.testing.assert_close(
        actual, torch.cat(expected, 1).float(), atol=2e-5, rtol=2e-5
    )
    torch.testing.assert_close(state, s.float(), atol=2e-5, rtol=2e-5)
