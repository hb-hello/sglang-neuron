# SPDX-License-Identifier: Apache-2.0
"""Offline chunking, padding, interleaving and prefix snapshot contracts."""

import pytest
import torch

from sglang_neuron.models.qwen4.graph import Graph
from tools.qwen4.cpu_fixture import Requests, initial_state, pair, resident_state, run

EOS = 2


def close(actual, expected):
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)


@pytest.fixture
def serving():
    ref, model = pair()
    graph = Graph(ref.config, 128).eval()
    graph.load_state_dict(model.state_dict())
    requests = Requests(graph, dtype=torch.float32)

    def reference(ids):
        return ref(torch.tensor([ids]), use_cache=False).logits[0]

    return requests, reference


@torch.no_grad()
def test_chunk_boundaries():
    _, model = pair()
    ids = torch.randint(3, 512, (128,))
    ids[[1, 62, 64]] = EOS
    positions = torch.arange(len(ids))
    expected, final = run(
        model, ids, positions, torch.tensor(len(ids)), initial_state(model)
    )
    for ends in ([1, 2, 19, 63, 64, 65, 119, 128], range(1, 129)):
        state = initial_state(model)
        start = 0
        for end in ends:
            sl = slice(start, end)
            actual, state = run(
                model, ids[sl], positions[sl], torch.tensor(end - start), state
            )
            close(actual, expected[sl])
            start = end
        close(state, final)


@torch.no_grad()
def test_padded_prefill_state():
    _, model = pair()
    short, padded = initial_state(model), initial_state(model)
    start = 0
    for valid, bucket in ((1, 64), (63, 128), (17, 32), (1, 1)):
        tokens = torch.randint(3, 512, (bucket,))
        tokens[valid:] = EOS
        positions = start + torch.arange(bucket).clamp_max(valid - 1)
        n = torch.tensor(valid)
        expected, short = run(model, tokens[:valid], positions[:valid], n, short)
        actual, padded = run(model, tokens, positions, n, padded)
        close(actual[:valid], expected)
        close(
            resident_state(model, padded, start + valid),
            resident_state(model, short, start + valid),
        )
        start += valid


@torch.no_grad()
def test_interleaved_requests(serving):
    """Requests of different lengths share steps, then a new one reuses a finished one's slot and pages."""
    requests, reference = serving
    live = {}

    def admit(name, ids, pages, slot):
        requests.clear(slot)
        for start in range(0, len(ids), 16):
            chunk = ids[start : start + 16]
            logits = requests.prefill(chunk, start, pages, slot, bucket=16)
        close(logits, reference(ids)[-1])
        live[name] = (ids, pages, slot)

    def decode(tokens):
        rows = []
        for (ids, pages, slot), token in zip(live.values(), tokens):
            rows.append((token, len(ids), pages, slot))
            ids.append(token)
        actual = requests.decode(rows, bucket=4)
        for logits, (ids, _, _) in zip(actual, live.values()):
            close(logits, reference(ids)[-1])

    admit("a", [17, EOS, 73, 81, 9], [9, 4], 3)
    decode([5])
    admit("b", list(range(3, 50)), [2, 11, 1, 6], 1)  # Crosses a page while decoding.
    for tokens in ([EOS, 40], [41, EOS], [42, 43]):
        decode(tokens)
    _, pages, slot = live.pop("a")
    admit("c", [7], pages, slot)
    decode([12, 13])


@torch.no_grad()
def test_branches_from_prefix(serving):
    """Two requests continue one cached prefix with shared pages and private copies of its snapshot."""
    requests, reference = serving
    prefix = torch.randint(3, 512, (32,)).tolist()
    # The snapshot must keep both the n-gram boundary and the tokens before it.
    prefix[5], prefix[30] = EOS, EOS
    shared, snapshot = [7, 3], 4
    requests.clear(1)
    for start in (0, 16):
        requests.prefill(prefix[start : start + 16], start, shared, 1, track=snapshot)
    saved = requests.snapshot(snapshot)
    assert all(torch.equal(saved[k], v) for k, v in requests.snapshot(1).items())

    branches = []
    for slot, page, suffix in ((2, 10, [EOS, 44, 45]), (3, 5, [90, 91, 92, 93, 94])):
        requests.copy(snapshot, slot)
        ids, pages = prefix + suffix, [*shared, page]
        logits = requests.prefill(suffix, 32, pages, slot, bucket=16)
        close(logits, reference(ids)[-1])
        branches.append((ids, pages, slot))
    for tokens in ((6, EOS), (8, 9)):
        rows = []
        for (ids, pages, slot), token in zip(branches, tokens):
            rows.append((token, len(ids), pages, slot))
            ids.append(token)
        for logits, (ids, _, _) in zip(requests.decode(rows), branches):
            close(logits, reference(ids)[-1])
    # A branch that wrote through to the snapshot would corrupt the next hit.
    assert all(torch.equal(saved[k], v) for k, v in requests.snapshot(snapshot).items())
