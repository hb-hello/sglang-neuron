# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

from sglang_neuron.models.qwen4.graph import Graph
from sglang_neuron.models.qwen4.model import Qwen4
from tools.qwen4.cpu_fixture import (
    Requests,
    checkpoint,
    initial_state,
    pair,
    reference_checkpoint,
    resident_state,
    run,
    tiny,
)


@torch.no_grad()
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_logits(dtype):
    ref, model = pair(dtype)
    ids = torch.randint(3, 512, (73,))
    ids[5] = 2
    expected = ref(ids[None], use_cache=False).logits[0]
    actual, _ = run(
        model, ids, torch.arange(len(ids)), torch.tensor(len(ids)), initial_state(model)
    )
    compare_logits(actual, expected)


def compare_logits(actual, expected):
    tol = 2e-5 if expected.dtype == torch.float32 else 0.01
    torch.testing.assert_close(actual.float(), expected.float(), atol=tol, rtol=tol)


@torch.no_grad()
def test_compiled_graph(tmp_path):
    ref, _ = pair()
    checkpoint(tmp_path, ref)
    with torch.device("meta"):
        graph = Graph(ref.config, 128)
    graph.load_weights(tmp_path, torch.device("cpu"))
    compiled = torch.compile(graph, backend="aot_eager", fullgraph=True, dynamic=False)
    requests = Requests(graph, compiled=compiled, dtype=torch.float32)

    for prompt in ([8, 2, 11, 12, 13], [7]):
        ids = torch.tensor(prompt)
        requests.clear(1)
        for start in (0, len(ids)):
            if start:
                [actual] = requests.decode([(ids[-1].item(), start, [3], 1)], bucket=2)
            else:
                actual = requests.prefill(prompt, 0, [3], 1, bucket=16)
            expected = ref(ids[None], use_cache=False).logits[0, -1]
            compare_logits(actual, expected)
            assert actual.argmax() == expected.argmax()
            ids = torch.cat((ids, actual.argmax().view(1)))


FORMATS = ("bf16", "fp8-trn2", "fp8-trn3")


def loaded_model(path, ref, limit, tp=1, rank=0):
    from sglang_neuron.models.qwen4.weights import Checkpoint

    with torch.device("meta"):
        model = Qwen4(ref.config, limit, tp=tp, group=rank if tp > 1 else None).eval()
        if ref.dtype == torch.bfloat16:
            model.bfloat16()
    Checkpoint(path).load(model, rank, "cpu")
    return model


@torch.no_grad()
@pytest.mark.parametrize(
    "tp,storage", [(2, "fp32"), (8, "fp32"), *((8, fmt) for fmt in FORMATS)]
)
def test_parallel(tmp_path, monkeypatch, tp, storage):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    from sglang_neuron.models.qwen4 import model as implementation

    ref = reference_checkpoint(tmp_path, storage, parallel=True)
    ids = torch.tensor([44, 2, 101, 17, 5, 3])
    barrier = Barrier(tp, timeout=20)
    parts = [None] * tp

    def reduce(rank, x):
        parts[rank] = x
        barrier.wait()
        result = sum(parts)
        barrier.wait()
        return result

    monkeypatch.setattr(implementation, "reduce_shards", reduce)

    @torch.no_grad()
    def worker(rank):
        model = loaded_model(tmp_path, ref, 128, tp, rank)
        state = initial_state(model)
        outputs = []
        for start, end in ((0, 5), (5, 6)):
            logits, state = run(
                model,
                ids[start:end],
                torch.arange(start, end),
                torch.tensor(end - start),
                state,
                rank,
            )
            outputs.append(logits)
        return torch.cat(outputs)

    with ThreadPoolExecutor(tp) as pool:
        output = torch.cat(list(pool.map(worker, range(tp))), -1)
    compare_logits(output, ref(ids[None], use_cache=False).logits[0])


@torch.no_grad()
@pytest.mark.parametrize("storage", FORMATS)
def test_generation(tmp_path, storage):
    ref = reference_checkpoint(tmp_path, storage)
    with torch.device("meta"):
        graph = Graph(ref.config, 128).bfloat16().eval()
    graph.load_weights(tmp_path, "cpu")
    requests, pages = Requests(graph), [5, 2, 7]
    ids = torch.tensor([7, 2, 12, 9, 5])
    prompt = len(ids)
    steps = []
    start = 0
    for step in range(33):  # One prefill and 32 single-token decode calls.
        end = len(ids)
        logits = requests.prefill(ids[start:].tolist(), start, pages, 1)
        steps.append(logits)
        if step < 32:
            ids = torch.cat((ids, logits.argmax().view(1)))
            start = end

    # Score the entire generated prefix in a single causal reference pass.
    expected = ref(ids[None], use_cache=False).logits[0, prompt - 1 :]
    actual = torch.stack(steps)
    compare_logits(actual, expected)
    # The reference may have several exactly tied BF16 winners. Require
    # a maximal score even on ties, without a near-tie tolerance.
    selected = expected.gather(1, actual.argmax(-1, keepdim=True))
    torch.testing.assert_close(selected, expected.amax(1, keepdim=True), atol=0, rtol=0)

    # Check graph state writeback against one unchunked pass on the same IDs.
    model = loaded_model(tmp_path, ref, 128)
    _, full = run(
        model, ids, torch.arange(len(ids)), torch.tensor(len(ids)), initial_state(model)
    )
    context, layers = resident_state(model, full, len(ids))
    state = requests.snapshot(1)
    recurrent = [s for layer, s in zip(model.layers, layers) if layer.linear_attn]
    attention = graph.layers[3].self_attn
    resident = [
        pool[pages].transpose(0, 1).flatten(1, 2)[:, : len(ids)]
        for pool in (attention.keys, attention.values)
    ]
    torch.testing.assert_close(
        (state["conv0"], state["temporal"], state["ple_conv"], *resident),
        (
            torch.cat([a for a, _, _ in recurrent]),
            torch.cat([b for _, b, _ in recurrent]),
            layers[1][2],
            *layers[3][:2],
        ),
        atol=0.01,
        rtol=0.01,
    )
    assert torch.equal(state["ple_tokens"] + ref.config.eos_token_id, context)


@torch.no_grad()
@pytest.mark.parametrize("storage", ("fp32", *FORMATS))
def test_context_edges(tmp_path, storage):
    ref = reference_checkpoint(tmp_path, storage)
    model = loaded_model(tmp_path, ref, 2048)
    ids = torch.randint(3, 512, (2048,))
    expected = ref(ids[None], use_cache=False).logits[0]
    state = initial_state(model)
    start = 0
    ends = (
        (63, 64, 65, 127, 128, 129, *range(257, 2047, 128), 2047, 2048)
        if storage == "fp32"
        else range(128, 2049, 128)
    )
    for end in ends:
        logits, state = run(
            model,
            ids[start:end],
            torch.arange(start, end),
            torch.tensor(end - start),
            state,
        )
        compare_logits(logits[-1], expected[end - 1])
        start = end


def test_context_limit():
    with pytest.raises(ValueError, match="dense attention"):
        Qwen4(tiny(), 2049)
    model = Qwen4(tiny(), 2048)
    with pytest.raises(ValueError, match="context limit"):
        run(
            model,
            torch.zeros(2049, dtype=torch.long),
            torch.arange(2049),
            torch.tensor(2049),
            initial_state(model),
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA GPU")
@torch.no_grad()
def test_cuda():
    ref, model = pair()
    ids = torch.tensor([5, 10, 2, 108, 91])
    model.cuda()
    logits, _ = run(
        model,
        ids.cuda(),
        torch.arange(5, device="cuda"),
        torch.tensor(5, device="cuda"),
        initial_state(model),
    )
    torch.testing.assert_close(
        logits.cpu(), ref(ids[None], use_cache=False).logits[0], atol=2e-5, rtol=2e-5
    )


def test_full_size_layout():
    from types import SimpleNamespace

    from sglang_neuron.models import contract
    from tools.kernels.qwen4_compile import configuration

    c = configuration(SimpleNamespace(config=None, layers=40))
    with torch.device("meta"):
        graph = Graph(c, 2048, tp=8).bfloat16()
    kinds = contract.declared_layer_kinds(
        c, "Qwen4", graph.layer_names, graph.sliding_windows, graph.state_families
    )
    spec = contract.derive(c, architecture="Qwen4", layers=kinds)
    assert len(spec.state_layer_ids()) == 30
    assert graph.layers[1].ple.ple_embedding.ngram_embedding.weight.shape == (
        20000448,
        128,
    )
    assert graph.layers[3].self_attn.k_proj.weight.shape == (256, 2048)
    assert graph.layers[0].linear_attn.in_proj_qkv.weight.shape == (1024, 2048)
    assert graph.lm_head.weight.shape == (31040, 2048)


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


def test_reject_invalid_tp():
    with pytest.raises(ValueError, match="divide evenly"):
        Qwen4(tiny(), 128, tp=3)
