# SPDX-License-Identifier: Apache-2.0
"""Offline checks of the HTTP range contract, header validation and FP8 block layout."""

import io
import json
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save

from tools.qwen4 import fetch_tensors as fetch
from tools.qwen4.check_checkpoint import PREFIX, validate_headers, validate_layout
from tools.qwen4.check_components import dequantize

SHARD = "model-00001-of-00001.safetensors"


@pytest.fixture
def remote(monkeypatch):
    index = {"weight_map": {"a": SHARD, "b": SHARD}, "metadata": {"total_size": 20}}
    payload = save(
        {
            "a": torch.arange(8).reshape(2, 4).bfloat16(),
            "b": torch.ones(2, dtype=torch.bfloat16),
        }
    )
    files = {
        SHARD: payload,
        "config.json": b"{}",
        fetch.INDEX: json.dumps(index).encode(),
    }

    def get(url, start, size):
        data = files[url.split("/")[-1]]
        if start is None:
            return len(data), data
        return len(data), data[start : start + size]

    monkeypatch.setattr(fetch, "download", get)
    return files


def test_ranges_and_offline(tmp_path, remote, monkeypatch):
    s = fetch.Snapshot(tmp_path)
    assert validate_headers(s) == 20
    assert s.tensor("a", row=1).tolist() == [4, 5, 6, 7]
    monkeypatch.setattr(
        fetch, "download", lambda *args: pytest.fail("network in offline mode")
    )
    cached = fetch.Snapshot(tmp_path, offline=True)
    assert cached.tensor("a", row=1).tolist() == [4, 5, 6, 7]
    with pytest.raises(FileNotFoundError):
        cached.tensor("a", row=0)
    with pytest.raises(IndexError):
        cached.tensor("a", row=2)
    with pytest.raises(ValueError, match="64 MiB"):
        cached.read(SHARD, 0, 65 << 20)


@pytest.mark.parametrize(
    "status,header", [(200, ""), (206, "bytes 1-8/32"), (206, "bytes 0-7/7")]
)
def test_reject_wrong_range(monkeypatch, status, header):
    response = io.BytesIO(b"12345678")
    response.status = status
    response.headers = {"Content-Range": header}
    monkeypatch.setattr(fetch.urllib.request, "urlopen", lambda *a, **kw: response)
    with pytest.raises(ValueError, match="range"):
        fetch.download("https://example.org/shard", 0, 8)
    assert response.closed


@pytest.mark.parametrize(
    "damage,message",
    [
        ("total", "total_size"),
        ("length", "file length"),
        ("gap", "gap or overlap"),
        ("overlap", "gap or overlap"),
        ("shape", "byte span"),
        ("dtype", "dtype"),
    ],
)
def test_invalid_headers(tmp_path, remote, damage, message):
    s = fetch.Snapshot(tmp_path)
    if damage == "total":
        s.index["metadata"]["total_size"] += 1
    elif damage == "length":
        s.sizes[SHARD] += 1
    elif damage in ("gap", "overlap"):
        shift = 1 if damage == "gap" else -1
        s.tensors["b"]["data_offsets"] = [16 + shift, 20 + shift]
    elif damage == "shape":
        s.tensors["b"]["shape"] = [3]
    else:
        s.tensors["b"]["dtype"] = "bad"
    with pytest.raises(ValueError, match=message):
        validate_headers(s)


@pytest.mark.parametrize(
    "damage,message",
    [
        ("missing", "missing indexed"),
        ("extra", "misindexed"),
        ("name", "shard list"),
        ("duplicate", "duplicate JSON"),
        ("size", "header size"),
    ],
)
def test_invalid_index(tmp_path, remote, damage, message):
    index = json.loads(remote[fetch.INDEX])
    if damage == "missing":
        index["weight_map"]["c"] = SHARD
    elif damage == "extra":
        del index["weight_map"]["b"]
    elif damage == "name":
        index["weight_map"]["a"] = "../other"
    elif damage == "size":
        remote[SHARD] = (1 << 30).to_bytes(8, "little")
    remote[fetch.INDEX] = json.dumps(index).encode()
    if damage == "duplicate":
        remote[fetch.INDEX] = b'{"a":1,"a":2}'
    with pytest.raises(ValueError, match=message):
        fetch.Snapshot(tmp_path)


def test_fp8_blocks():
    scale = torch.tensor([[1.0, 2.0], [4.0, 8.0]])
    data = {
        "x": torch.ones((256, 256), dtype=torch.float8_e4m3fn),
        "x_scale_inv": scale,
    }
    s = SimpleNamespace(tensor=data.__getitem__)
    torch.testing.assert_close(
        dequantize(s, "x"), scale.repeat_interleave(128, 0).repeat_interleave(128, 1)
    )
    scale[0, 1] = torch.nan
    with pytest.raises(ValueError, match="invalid FP8 scale"):
        dequantize(s, "x")


def test_missing_expert_scale():
    cfg = SimpleNamespace(
        hidden_size=256, moe_intermediate_size=128, num_experts=1, num_hidden_layers=1
    )
    name = PREFIX + "0.mlp.experts.0.gate_proj.weight"
    snapshot = SimpleNamespace(
        precision="fp8", tensors={name: {"dtype": "F8_E4M3", "shape": [128, 256]}}
    )
    with pytest.raises(ValueError, match="gate_proj.weight_scale_inv"):
        validate_layout(snapshot, cfg)


def test_ple_hash_layout(tmp_path):
    from sglang_neuron.models.qwen4.model import Qwen4
    from tools.qwen4.check_checkpoint import MetaCheckpoint
    from tools.qwen4.cpu_fixture import tiny

    c = tiny()
    c.split_ngram_parts = 8
    with torch.device("meta"):
        model = Qwen4(c, tp=2)
    ple = model.layers[1].ple
    base = PREFIX + "1.ple.ple_embedding."
    values = {
        base + "layer_multipliers": list(ple.layout.multipliers),
        base + "ngram_heads_vocab_sizes": list(ple.layout.head_vocab_sizes),
        base + "ngram_heads_offsets": list(ple.layout.head_offsets),
    }
    entries = {k: {"dtype": "I64", "shape": [len(v)]} for k, v in values.items()}
    rows, dim = ple.ple_embedding.ngram_embedding.weight.shape
    for i in range(c.split_ngram_parts):
        entries[base + f"ngram_embedding.shard_{i}.weight"] = {
            "dtype": "BF16",
            "shape": [rows * 2 // c.split_ngram_parts, dim],
        }
    (tmp_path / fetch.INDEX).write_text(
        json.dumps({"weight_map": dict.fromkeys(entries, SHARD)})
    )
    s = SimpleNamespace(
        path=tmp_path,
        precision="bf16",
        tensors=entries,
        tensor=lambda k: torch.tensor(values[k]),
    )
    MetaCheckpoint(s, model)
    values[base + "ngram_heads_offsets"][1] += 1
    with pytest.raises(ValueError, match="PLE hash"):
        MetaCheckpoint(s, model)


def test_compiler_config_drift():
    from tools.kernels.qwen4_compile import configuration
    from tools.qwen4.check_checkpoint import validate_config

    text = vars(configuration(SimpleNamespace(config=None, layers=40)))
    text["dtype"] = "bfloat16"
    s = SimpleNamespace(
        config={"text_config": text, "model_type": "qwen4_moe"}, precision="bf16"
    )
    validate_config(s)
    text["rope_parameters"]["rope_theta"] *= 2
    with pytest.raises(ValueError, match="rope_parameters"):
        validate_config(s)


def test_checkpoint_view(tmp_path):
    from sglang_neuron.models.catalog import model_spec
    from tools.qwen4.prepare_checkpoint import prepare

    source, view = tmp_path / "source", tmp_path / "view"
    source.mkdir()
    config = {
        "model_type": "qwen4_moe",
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "text_config": {
            "num_experts": 256,
            "ple_layer_ids": [2],
            "indexer_n_heads": 4,
            "indexer_budget": 2048,
        },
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
    from tools.qwen4.cpu_fixture import Requests, pair

    ref, _ = pair(torch.bfloat16)
    path = tmp_path / "model.safetensors"
    save_file(ref.state_dict(), path)
    with torch.device("meta"):
        graph = Graph(ref.config, 128).bfloat16()
    graph.load_weights(tmp_path, torch.device("cpu"))
    ids = torch.tensor([9, 301, 12, 2, 387])
    actual = Requests(graph).prefill(ids.tolist(), 0, [1], 1)
    expected = ref(ids[None], use_cache=False).logits[0, -1]
    torch.testing.assert_close(actual.float(), expected.float(), atol=0.01, rtol=0.01)


def test_refuse_incomplete_fp8_config(tmp_path):
    from tools.qwen4.prepare_checkpoint import prepare

    config = {
        "model_type": "qwen4_moe",
        "text_config": {"num_experts": 256},
        "quantization_config": {"quant_method": "fp8"},
    }
    (tmp_path / "config.json").write_text(json.dumps(config))
    with pytest.raises(ValueError, match="BF16"):
        prepare(tmp_path, tmp_path / "view")
