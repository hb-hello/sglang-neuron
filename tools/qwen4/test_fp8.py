# SPDX-License-Identifier: Apache-2.0
"""Offline FP8 loader tests. No accelerator backend is needed."""

import json
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from sglang_neuron.models.qwen4.checkpoint_format import check_fp8_target
from sglang_neuron.models.qwen4.graph import Graph
from sglang_neuron.models.qwen4.layers import decode_blocks, decode_e4m3
from sglang_neuron.models.qwen4.model import PLE as PLEModule
from sglang_neuron.models.qwen4.model import Experts
from sglang_neuron.models.qwen4.weights import Checkpoint, quantize_rows
from tools.kernels.qwen4_compile import configuration
from tools.qwen4.cpu_fixture import checkpoint, tiny
from tools.qwen4.prepare_checkpoint import prepare
from tools.qwen4.test_model import pair

QUANT = {"quant_method": "fp8", "weight_block_size": [128, 128]}
EXPERT = "layers.0.mlp.experts."
PLE = "layers.1.ple.ple_embedding.ngram_embedding."


def fp8_config(c):
    c.neuron_checkpoint_format = "fp8"
    return c


def write_config(path):
    cfg = {
        "model_type": "qwen4_moe",
        "quantization_config": QUANT,
        "text_config": {
            "num_experts": 8,
            "num_hidden_layers": 1,
            "layer_types": ["linear_attention"],
            "ple_layer_ids": [],
        },
    }
    (path / "config.json").write_text(json.dumps(cfg))
    return cfg


@torch.no_grad()
@pytest.mark.parametrize("target", ["trn2", "trn3"])
def test_fp8_round_trip(tmp_path, target):
    source, view = tmp_path / "raw", tmp_path / "text"
    source.mkdir()
    ref, _ = pair(torch.bfloat16)
    checkpoint(source, ref, fp8=True)
    cfg = write_config(source)
    prepare(source, view)
    assert json.loads((source / "config.json").read_text()) == cfg
    assert (
        configuration(
            SimpleNamespace(config=source / "config.json", layers=1)
        ).num_experts
        == 8
    )
    prepared = json.loads((view / "config.json").read_text())
    assert "quantization_config" not in prepared
    assert prepared["text_config"]["neuron_checkpoint_format"] == "fp8"
    ref.config.neuron_fp8_target = target
    with torch.device("meta"):
        graph = Graph(fp8_config(ref.config), 128).bfloat16()
    graph.load_weights(view, "cpu")
    weights = {k.removeprefix("model."): v for k, v in ref.named_parameters()}
    for key, value in graph.named_parameters():
        if key.endswith("_scale"):
            assert value.dtype == torch.float32
            continue
        if ".experts." in key:
            assert value.dtype == torch.uint8
            if target == "trn2":
                assert decode_e4m3(value).abs().max() <= 240
                continue
            assert decode_e4m3(value).abs().max() > 240
            scale = graph.get_parameter(key.replace("_proj", "_scale"))
            value = decode_blocks(value, scale)
            if "down_proj" in key:
                value = value.transpose(1, 2)
        if key == PLE + "weight":
            assert value.dtype == torch.uint8
            decoded = decode_e4m3(value)
            assert decoded.max() > 240 and decoded.min() < -240
            value = (decoded * graph.layers[1].ple.ngram_scale.float()).bfloat16()
        torch.testing.assert_close(value, weights[key], atol=0, rtol=0)
    ids = torch.tensor([7, 2, 12, 9, 5, 7])
    for start, end in ((0, 5), (5, 6)):
        actual = graph(
            ids[start:end],
            torch.arange(start, end),
            {},
            torch.tensor([end - start - 1]),
            torch.tensor([0]),
        )
        expected = ref(ids[None, :end], use_cache=False).logits[:, -1]
        torch.testing.assert_close(
            actual.float(), expected.float(), atol=0.01, rtol=0.01
        )
        assert actual.argmax() == expected.argmax()


def test_decode_every_code():
    codes = torch.arange(256, dtype=torch.uint8)
    codes = codes[(codes & 0x7F) != 0x7F]
    expected = codes.view(torch.float8_e4m3fn).float()
    # Compare bits so that negative zero counts.
    assert torch.equal(decode_e4m3(codes).view(torch.int32), expected.view(torch.int32))


@torch.no_grad()
@pytest.mark.parametrize("tp", [1, 8])
def test_ple_lookup(tmp_path, tp):
    """The ranks' decoded rows sum to a lookup in the expanded BF16 table."""
    write_config(tmp_path)
    c = fp8_config(tiny())
    with torch.device("meta"):
        total = PLEModule(c, 0, 1, None).rows
    dim = c.ple_embed_dim // (2 * c.heads_per_ngram)
    codes = (torch.arange(total * dim) * 37 % 256).to(torch.uint8)
    codes[(codes & 0x7F) == 0x7F] = 0x7E
    codes = codes.view(total, dim)
    scale = torch.tensor([0.00311], dtype=torch.bfloat16)
    parts = codes.view(torch.float8_e4m3fn).chunk(8)
    data = {f"{PLE}shard_{i}.weight": p.contiguous() for i, p in enumerate(parts)}
    data[PLE + "weight_scale"] = scale
    save_file(data, tmp_path / "model.safetensors")
    ckpt = Checkpoint(tmp_path)
    ids = torch.arange(total).view(-1, 2 * c.heads_per_ngram)
    actual = 0
    for rank in range(tp):
        ple = PLEModule(c, 0, tp, None).bfloat16()
        table = ckpt.table(PLE + "weight", ple.rows, rank, tp)
        assert torch.equal(table, codes[rank * ple.rows : (rank + 1) * ple.rows])
        ple.ple_embedding.ngram_embedding.weight.copy_(table)
        ple.ngram_scale = ckpt.ple_scale(PLE + "weight")
        actual = actual + ple.lookup(ids, rank, torch.bfloat16)
    table = (codes.view(torch.float8_e4m3fn).float() * scale.float()).bfloat16()
    assert actual.dtype == torch.bfloat16
    assert torch.equal(actual, table[ids].flatten(1))


def test_ple_scale_must_fit_bf16(tmp_path):
    write_config(tmp_path)
    save_file(
        {PLE + "weight_scale": torch.tensor([0.1])}, tmp_path / "model.safetensors"
    )
    with pytest.raises(ValueError, match="exact in BF16"):
        Checkpoint(tmp_path).ple_scale(PLE + "weight")


@pytest.mark.parametrize("name", [PLE + "shard_0.weight", EXPERT + "0.up_proj.weight"])
@pytest.mark.parametrize("code", [0x7F, 0xFF])
def test_nan_codes(tmp_path, code, name):
    write_config(tmp_path)
    codes = torch.zeros(8, 8, dtype=torch.uint8)
    codes[3, 5] = code
    save_file({name: codes.view(torch.float8_e4m3fn)}, tmp_path / "model.safetensors")
    ckpt = Checkpoint(tmp_path)
    for load in (ckpt.read, ckpt.codes):
        with pytest.raises(ValueError, match="NaN"):
            load(name)


@pytest.mark.parametrize("fp8", [False, True])
def test_format_mismatch(tmp_path, fp8):
    ref, _ = pair(torch.bfloat16)
    checkpoint(tmp_path, ref, fp8=fp8)
    if fp8:
        write_config(tmp_path)
    else:
        fp8_config(ref.config)
    with torch.device("meta"):
        graph = Graph(ref.config, 128).bfloat16()
    with pytest.raises(ValueError, match="storage format"):
        graph.load_weights(tmp_path, "cpu")


@torch.no_grad()
def test_experts_need_fp8_checkpoint(tmp_path):
    """The experts alone are enough to reject a BF16 checkpoint."""
    ref, _ = pair(torch.bfloat16)
    checkpoint(tmp_path, ref)
    c = fp8_config(tiny())
    c.ple_layer_ids = []
    with torch.device("meta"):
        graph = Graph(c, 128).bfloat16()
    with pytest.raises(ValueError, match="storage format"):
        graph.load_weights(tmp_path, "cpu")


def expert_checkpoint(path, c):
    """Every code and a distinct FP32 scale per block, for all three projections."""
    write_config(path)
    data = {}
    w, h = c.moe_intermediate_size, c.hidden_size
    generator = torch.Generator().manual_seed(7)
    for i in range(c.num_experts):
        for proj, shape in (("gate", (w, h)), ("up", (w, h)), ("down", (h, w))):
            codes = torch.randint(0, 256, shape, dtype=torch.uint8, generator=generator)
            codes[(codes & 0x7F) == 0x7F] = 0x7E
            blocks = [(n + 127) // 128 for n in shape]
            name = f"{EXPERT}{i}.{proj}_proj.weight"
            data[name] = codes.view(torch.float8_e4m3fn)
            data[name + "_scale_inv"] = 1e-4 + 1e-3 * torch.rand(
                blocks, generator=generator
            )
    save_file(data, path / "model.safetensors")
    return Checkpoint(path)


def load_experts(ckpt, c, rank, tp):
    module = Experts(c, tp).bfloat16()
    for name, param in module.named_parameters():
        if name.endswith("_scale"):
            value = ckpt.expert_scale(EXPERT + name, c, rank, tp)
        else:
            raw = param.dtype == torch.uint8
            value = ckpt.expert(EXPERT + name, c, rank, tp, raw)
        assert (value.shape, value.dtype) == (param.shape, param.dtype)
        param.copy_(value)
    return module


# TP8 at width 512 puts two ranks in one block. Width 384 at TP2 straddles a block
# boundary, and the last case has partial blocks on both axes.
@torch.no_grad()
@pytest.mark.parametrize(
    "width,hidden,tp", [(512, 256, 1), (512, 256, 8), (384, 256, 2), (48, 136, 2)]
)
def test_experts_match_bf16(tmp_path, width, hidden, tp):
    """FP8 storage reproduces the expanded BF16 experts bit for bit on every rank."""
    c = SimpleNamespace(num_experts=3, moe_intermediate_size=width, hidden_size=hidden)
    ckpt = expert_checkpoint(tmp_path, c)
    stored = SimpleNamespace(**vars(c), neuron_checkpoint_format="fp8")
    x = torch.randn(19, hidden, generator=torch.Generator().manual_seed(1)).bfloat16()
    ids = torch.stack([torch.arange(19) % 3, (torch.arange(19) + 1) % 3], 1)
    weights = torch.tensor([[0.75, 0.25]], dtype=torch.bfloat16).expand(19, 2)
    for rank in range(tp):
        fp8 = load_experts(ckpt, stored, rank, tp)
        bf16 = load_experts(ckpt, c, rank, tp)
        every = torch.arange(3)
        gate_up, down = (
            fp8.select(name, every, torch.bfloat16) for name in ("gate_up", "down")
        )
        assert torch.equal(gate_up, bf16.gate_up_proj)
        assert torch.equal(down.transpose(1, 2), bf16.down_proj)
        assert torch.equal(fp8(x, ids, weights), bf16(x, ids, weights))


def test_expert_codes_above_240():
    """Every code expands exactly, including those that need Trn3's E4M3FN range."""
    codes = torch.arange(256, dtype=torch.uint8)
    codes[(codes & 0x7F) == 0x7F] = 0x7E
    codes = codes.view(1, 2, 128)
    value = decode_blocks(codes, torch.ones(1, 1, 1))
    assert value.max() == 448 and value.min() == -448
    assert torch.equal(value.float(), decode_e4m3(codes))


def test_fp8_targets():
    for family in ("trn2", "trn3"):
        assert check_fp8_target(family) == family
    with pytest.raises(ValueError, match="unsupported"):
        check_fp8_target("trn1")


def test_trn2_zero_and_signed_rows():
    weight = torch.tensor([[0.0, 0.0], [-448.0, 224.0]])
    codes, scale = quantize_rows(weight)
    torch.testing.assert_close(scale, torch.tensor([[1.0], [448 / 240]]))
    assert torch.equal(decode_e4m3(codes), torch.tensor([[0.0, 0.0], [-240.0, 120.0]]))


def test_trn2_shards(tmp_path):
    c = fp8_config(
        SimpleNamespace(
            num_experts=2,
            moe_intermediate_size=512,
            hidden_size=256,
            neuron_fp8_target="trn2",
        )
    )
    ckpt = expert_checkpoint(tmp_path, c)
    for tp in (1, 8):
        module = Experts(c, tp).bfloat16()
        for rank in range(tp):
            module.load_state_dict(ckpt.row_experts(EXPERT.rstrip("."), c, rank, tp))
            for j in range(c.num_experts):
                for proj in ("gate", "up", "down"):
                    name = f"{EXPERT}{j}.{proj}_proj.weight"
                    weight = ckpt._tensor(name)[0].float()
                    blocks = ckpt._tensor(name + "_scale_inv")[0]
                    weight *= blocks.repeat_interleave(128, 0).repeat_interleave(128, 1)
                    scale = weight.abs().amax(1, keepdim=True) / 240
                    codes = (weight / scale).to(torch.float8_e4m3fn).view(torch.uint8)
                    if proj == "down":
                        assert torch.equal(module.down_scale[j], scale.T)
                        assert torch.equal(
                            module.down_proj[j], codes.chunk(tp, 1)[rank].T
                        )
                    else:
                        part = int(proj == "up")
                        assert torch.equal(
                            module.gate_up_scale[j].chunk(2)[part],
                            scale.chunk(tp)[rank],
                        )
                        assert torch.equal(
                            module.gate_up_proj[j].chunk(2)[part], codes.chunk(tp)[rank]
                        )


def test_dtype_cast_keeps_scales():
    c = SimpleNamespace(
        num_experts=1,
        moe_intermediate_size=128,
        hidden_size=128,
        neuron_checkpoint_format="fp8",
    )
    module = Experts(c, 1)
    module.down_scale.fill_(0.1)
    module.bfloat16()
    assert module.gate_up_proj.dtype == torch.uint8
    assert module.down_scale.dtype == torch.float32
    assert module.down_scale.item() == torch.tensor(0.1).item()
    assert module.to("meta").down_scale.is_meta


def test_split_blocks_across_files_and_tp_ranks(tmp_path):
    # Production expert width 512 at TP8 has two ranks sharing each scale block.
    write_config(tmp_path)
    cfg = SimpleNamespace(num_experts=1, moe_intermediate_size=512)
    weights, scales, ref = {}, {}, {}
    for i, proj in enumerate(("gate", "up", "down")):
        name = f"{EXPERT}0.{proj}_proj.weight"
        shape = (256, 512) if proj == "down" else (512, 256)
        weights[name] = torch.full(shape, i + 1, dtype=torch.float32).to(
            torch.float8_e4m3fn
        )
        scale = torch.arange(1, 9, dtype=torch.float32).view(shape[0] // 128, -1) / 17
        scales[name + "_scale_inv"] = scale
        ref[proj] = (
            (i + 1) * scale.repeat_interleave(128, 0).repeat_interleave(128, 1)
        ).bfloat16()
    save_file(weights, tmp_path / "weights.safetensors")
    save_file(scales, tmp_path / "scales.safetensors")
    index = {
        **dict.fromkeys(weights, "weights.safetensors"),
        **dict.fromkeys(scales, "scales.safetensors"),
    }
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": index})
    )
    ckpt = Checkpoint(tmp_path)
    for rank in range(8):
        sl = slice(64 * rank, 64 * (rank + 1))
        gate_up = ckpt.expert(EXPERT + "gate_up_proj", cfg, rank, 8)
        down = ckpt.expert(EXPERT + "down_proj", cfg, rank, 8)
        torch.testing.assert_close(
            gate_up[0], torch.cat([ref["gate"][sl], ref["up"][sl]]), rtol=0, atol=0
        )
        torch.testing.assert_close(down[0], ref["down"][:, sl], rtol=0, atol=0)


@pytest.mark.parametrize(
    "name,scale_name",
    [
        (EXPERT + "0.gate_proj.weight", EXPERT + "0.gate_proj.weight_scale_inv"),
        (PLE + "shard_0.weight", PLE + "weight_scale"),
    ],
)
@pytest.mark.parametrize(
    "bad", ["missing", "shape", "negative", "nan", "inf", "zero", "dtype"]
)
def test_bad_fp8_scale(tmp_path, name, scale_name, bad):
    ple = name.startswith(PLE)
    c = SimpleNamespace(num_experts=1, moe_intermediate_size=8, hidden_size=8)
    write_config(tmp_path)
    data = {name: torch.ones(8, 8).to(torch.float8_e4m3fn)}
    if bad != "missing":
        scale = torch.ones(1 if ple else (1, 1))
        if bad == "shape":
            scale = torch.ones(2)
        elif bad == "dtype":
            scale = scale.int()
        else:
            scale.fill_(
                {"negative": -1, "nan": torch.nan, "inf": torch.inf, "zero": 0}[bad]
            )
        data[scale_name] = scale
    save_file(data, tmp_path / "model.safetensors")
    ckpt = Checkpoint(tmp_path)
    with pytest.raises(ValueError, match="FP8 scale"):
        ckpt.ple_scale(PLE + "weight") if ple else ckpt.read(name)
    if not ple:
        with pytest.raises(ValueError, match="FP8 scale"):
            ckpt.expert_scale(EXPERT + "gate_up_scale", c, 0, 1)


@pytest.mark.parametrize(
    "field,value",
    [
        ("quant_method", "int8"),
        ("weight_block_size", [64, 128]),
        ("activation_scheme", "static"),
        ("weight_per_tensor", True),
    ],
)
def test_unknown_quantization(tmp_path, field, value):
    cfg = write_config(tmp_path)
    cfg["quantization_config"] = {**QUANT, field: value}
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match="128x128"):
        prepare(tmp_path, tmp_path / "view")
    with pytest.raises(ValueError, match="128x128"):
        configuration(SimpleNamespace(config=tmp_path / "config.json", layers=1))
