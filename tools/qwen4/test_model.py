# SPDX-License-Identifier: Apache-2.0
import pytest
import torch
from transformers import Qwen4MoeForCausalLM, Qwen4MoeTextConfig

from sglang_neuron.models.qwen4.model import Qwen4
from tools.qwen4.cpu_fixture import checkpoint, tiny


def pair(dtype=torch.float32):
    torch.manual_seed(42)
    c = tiny()
    ref = Qwen4MoeForCausalLM(c).eval().to(dtype)
    model = Qwen4(c, 128).eval().to(dtype)
    params = {k.removeprefix("model."): v for k, v in ref.named_parameters()}
    model.load_state_dict({k: params[k] for k in model.state_dict()})
    return ref, model


@torch.no_grad()
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_logits(dtype):
    ref, model = pair(dtype)
    ids = torch.randint(3, 512, (73,))
    ids[5] = 2
    expected = ref(ids[None], use_cache=False).logits[0]
    actual, _ = model(
        ids, torch.arange(len(ids)), torch.tensor(len(ids)), model.initial_state()
    )
    tol = 2e-5 if dtype == torch.float32 else 0.01
    torch.testing.assert_close(actual.float(), expected.float(), atol=tol, rtol=tol)


@torch.no_grad()
def test_graph(tmp_path):
    from sglang_neuron.models.qwen4.graph import Graph

    ref, _ = pair()
    checkpoint(tmp_path, ref)
    with torch.device("meta"):
        graph = Graph(ref.config, 128)
    graph.load_weights(tmp_path, torch.device("cpu"))
    run = torch.compile(graph, backend="aot_eager", fullgraph=True, dynamic=False)

    def step(ids, start, padding):
        positions = torch.arange(len(ids) + padding).clamp_max(len(ids) - 1) + start
        return run(
            torch.nn.functional.pad(ids, (0, padding)),
            positions,
            {},
            torch.tensor([len(ids) - 1]),
            torch.tensor([0]),
        )[0]

    for prompt in ([8, 2, 11, 12, 13], [7]):
        ids = torch.tensor(prompt)
        actual = step(ids, 0, 8 - len(ids))
        for _ in range(4):
            expected = ref(ids[None], use_cache=False).logits[0, -1]
            torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)
            assert actual.argmax() == expected.argmax()
            ids = torch.cat((ids, actual.argmax().view(1)))
            actual = step(ids[-1:], len(ids) - 1, 0)


@torch.no_grad()
@pytest.mark.parametrize("tp", [2, 8])
def test_parallel(tmp_path, monkeypatch, tp):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    from sglang_neuron.models.qwen4 import model as implementation
    from sglang_neuron.models.qwen4.weights import Checkpoint

    config = tiny()
    config.num_attention_heads = config.linear_num_key_heads = 8
    config.linear_num_value_heads = 16
    torch.manual_seed(123)
    ref = Qwen4MoeForCausalLM(config).eval()
    checkpoint(tmp_path, ref)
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
        model = Qwen4(ref.config, 128, tp=tp, group=rank)
        Checkpoint(tmp_path).load(model, rank, "cpu")
        return model(
            ids,
            torch.arange(len(ids)),
            torch.tensor(len(ids)),
            model.initial_state(),
            rank,
        )[0]

    with ThreadPoolExecutor(tp) as pool:
        output = torch.cat(list(pool.map(worker, range(tp))), -1)
    torch.testing.assert_close(
        output, ref(ids[None], use_cache=False).logits[0], atol=2e-5, rtol=2e-5
    )


@torch.no_grad()
def test_context_limit():
    ref, model = pair()
    with pytest.raises(ValueError, match="dense attention"):
        Qwen4(ref.config, 2049)
    model.limit = 2048
    ids = torch.randint(0, 512, (2048,))
    positions = torch.arange(2048)
    state = model.initial_state()
    for start in range(0, len(ids), 128):
        end = start + 128
        logits, state = model(
            ids[start:end], positions[start:end], torch.tensor(128), state
        )
    expected = ref(ids[None], use_cache=False, logits_to_keep=1).logits[0, -1]
    torch.testing.assert_close(logits[-1], expected, atol=2e-5, rtol=2e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA GPU")
@torch.no_grad()
def test_cuda():
    ref, model = pair()
    ids = torch.tensor([5, 10, 2, 108, 91])
    model.cuda()
    logits, _ = model(
        ids.cuda(),
        torch.arange(5, device="cuda"),
        torch.tensor(5, device="cuda"),
        model.initial_state(),
    )
    torch.testing.assert_close(
        logits.cpu(), ref(ids[None], use_cache=False).logits[0], atol=2e-5, rtol=2e-5
    )


def test_full_size_layout():
    from sglang_neuron.models import contract
    from sglang_neuron.models.qwen4.graph import Graph

    c = Qwen4MoeTextConfig(
        num_experts=256,
        num_experts_per_tok=8,
        hc_lowrank=256,
        output_gate_type="sigmoid",
        ple_layer_ids=[2],
        eos_token_id=248044,
        ngram_vocab_size_base=10000000,
        make_ngram_vocab_size_divisible_by=512,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10000000.0,
            "partial_rotary_factor": 0.25,
        },
    )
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


def test_checkpoint_view(tmp_path):
    import json
    from types import SimpleNamespace

    from sglang_neuron.models.catalog import model_spec
    from tools.qwen4.prepare_checkpoint import prepare

    source, view = tmp_path / "source", tmp_path / "view"
    source.mkdir()
    config = {
        "model_type": "qwen4_moe",
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "text_config": {"num_experts": 256, "ple_layer_ids":[2], "indexer_n_heads":4, "indexer_budget":2048},
        "vision_config": {"model_type": "qwen4_moe"},
    }
    (source / "config.json").write_text(json.dumps(config))
    (source / "model.safetensors").touch()
    prepare(source, view)
    assert (view / "model.safetensors").samefile(source / "model.safetensors")
    assert json.loads((source / "config.json").read_text()) == config
    result = json.loads((view / "config.json").read_text())
    assert (
        result["language_model_only"]
        and result["text_config"]["model_type"] == "qwen4_exp_text"
    )
    text = result["text_config"]
    assert text["neuron_ple_layer_ids"] == [2] and "ple_layer_ids" not in text
    assert not any(key.startswith("indexer_") for key in text)
    assert text["neuron_indexer_n_heads"] == 4 and text["neuron_indexer_budget"] == 2048
    for path in (source, view):
        assert (
            model_spec(SimpleNamespace(model_path=path))[1].package
            == "sglang_neuron.models.qwen4"
        )
    with pytest.raises(FileExistsError):
        prepare(source, view)


@torch.no_grad()
def test_fused_checkpoint(tmp_path):
    from safetensors.torch import save_file

    from sglang_neuron.models.qwen4.graph import Graph

    ref, _ = pair(torch.bfloat16)
    path = tmp_path / "model.safetensors"
    save_file(ref.state_dict(), path)
    with torch.device("meta"):
        graph = Graph(ref.config, 128).bfloat16()
    graph.load_weights(tmp_path, torch.device("cpu"))
    ids = torch.tensor([9, 301, 12, 2, 387])
    actual = graph(ids, torch.arange(5), {}, torch.tensor([4]), torch.tensor([0]))
    expected = ref(ids[None], use_cache=False).logits[:, -1]
    torch.testing.assert_close(actual.float(), expected.float(), atol=0.01, rtol=0.01)


@torch.no_grad()
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_unread_kv_nan(dtype):
    """Poison unused context and scratch entries before padded prefill and decode."""
    _, model = pair(dtype)
    clean, dirty = model.initial_state(), model.initial_state()
    for tokens, positions, valid in [
        ([8, 2, 11, 0, 0], [0, 1, 2, 2, 2], 3),
        ([7], [3], 1),
    ]:
        keys, values, _ = dirty[1][3]
        keys[positions[0] :].fill_(torch.nan)
        values[positions[0] :].fill_(torch.nan)
        args = torch.tensor(tokens), torch.tensor(positions), torch.tensor(valid)
        expected, clean = model(*args, clean)
        actual, dirty = model(*args, dirty)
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
    actual, _ = model(ids, torch.arange(128), torch.tensor(128), model.initial_state())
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
