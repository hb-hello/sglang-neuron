# SPDX-License-Identifier: Apache-2.0
"""Offline chunking, padding and single-request state contracts."""

import pytest
import torch

from sglang_neuron.models.qwen4.graph import Graph
from sglang_neuron.models.qwen4.model import Qwen4
from tools.qwen4.cpu_fixture import tiny
from tools.qwen4.test_model import pair


def close(actual, expected):
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)


def resident_state(model, state):
    history, layers = state
    # The second half of attention storage is scratch for padded writes.
    return history, [
        (a[: model.limit], b[: model.limit], ple) if layer.self_attn else (a, b, ple)
        for layer, (a, b, ple) in zip(model.layers, layers)
    ]


@torch.no_grad()
def test_chunk_boundaries():
    _, model = pair()
    ids = torch.randint(3, 512, (128,))
    ids[[1, 62, 64]] = 2
    positions = torch.arange(len(ids))
    expected, final = model(
        ids, positions, torch.tensor(len(ids)), model.initial_state()
    )
    for ends in ([1, 2, 19, 63, 64, 65, 119, 128], range(1, 129)):
        state = model.initial_state()
        start = 0
        for end in ends:
            sl = slice(start, end)
            actual, state = model(
                ids[sl], positions[sl], torch.tensor(end - start), state
            )
            close(actual, expected[sl])
            start = end
        close(state, final)


@torch.no_grad()
def test_padded_prefill_state():
    _, model = pair()
    short, padded = model.initial_state(), model.initial_state()
    start = 0
    for valid, bucket in ((1, 64), (63, 128), (17, 32), (1, 1)):
        tokens = torch.randint(3, 512, (bucket,))
        tokens[valid:] = 2
        positions = start + torch.arange(bucket).clamp_max(valid - 1)
        n = torch.tensor(valid)
        expected, short = model(tokens[:valid], positions[:valid], n, short)
        actual, padded = model(tokens, positions, n, padded)
        close(actual[:valid], expected)
        close(resident_state(model, padded), resident_state(model, short))
        start += valid


@torch.no_grad()
def test_graph_request_isolation():
    ref, model = pair()
    graph = Graph(ref.config, 128).eval()
    graph.load_state_dict(model.state_dict())
    graph.allocate_state()
    a = torch.tensor([17, 2, 73, 81, 9])
    b = torch.arange(3, 96)
    for ids in (a, b, a):
        expected = ref(ids[None], use_cache=False).logits[0]
        for start, end in ((0, len(ids) - 1), (len(ids) - 1, len(ids))):
            actual = graph(
                ids[start:end],
                torch.arange(start, end),
                {},
                torch.tensor([end - start - 1]),
                torch.tensor([0]),
            )
            close(actual[0], expected[end - 1])


@torch.no_grad()
def test_context_edges():
    ref, model = pair()
    model.limit = 2048
    ids = torch.randint(3, 512, (2048,))
    expected = ref(ids[None], use_cache=False).logits[0]
    state = model.initial_state()
    start = 0
    for end in (63, 64, 65, 127, 128, 129, *range(257, 2047, 128), 2047, 2048):
        logits, state = model(
            ids[start:end], torch.arange(start, end), torch.tensor(end - start), state
        )
        close(logits[-1], expected[end - 1])
        start = end
    with pytest.raises(ValueError, match="single sequence"):
        model(
            torch.zeros(2049, dtype=torch.long),
            torch.arange(2049),
            torch.tensor(2049),
            state,
        )


@pytest.mark.parametrize(
    "field,value,message",
    [
        ("num_attention_heads", 3, "divide evenly"),
        ("layer_types", ["linear_attention"], "layer count"),
        ("attention_bias", True, "bias-free"),
        ("tie_word_embeddings", True, "untied"),
        ("rope_parameters", {"rope_type": "linear"}, "scaled rotary"),
        ("indexer_budget", 1, "dense attention"),
    ],
)
def test_invalid_config(field, value, message):
    c = tiny()
    setattr(c, field, value)
    with pytest.raises(ValueError, match=message):
        Qwen4(c, 128)


def test_reject_invalid_tp_and_batch():
    with pytest.raises(ValueError, match="divide evenly"):
        Qwen4(tiny(), 128, tp=3)
    graph = Graph(tiny(), 128)
    with pytest.raises(ValueError, match="one active request"):
        graph(
            torch.tensor([1, 2]),
            torch.arange(2),
            {},
            torch.tensor([0, 1]),
            torch.tensor([0]),
        )


def test_refuse_quantized_serving_checkpoint(tmp_path):
    import json

    from tools.qwen4.prepare_checkpoint import prepare

    config = {
        "model_type": "qwen4_moe",
        "text_config": {"num_experts": 256},
        "quantization_config": {"quant_method": "fp8"},
    }
    (tmp_path / "config.json").write_text(json.dumps(config))
    with pytest.raises(ValueError, match="BF16"):
        prepare(tmp_path, tmp_path / "view")
