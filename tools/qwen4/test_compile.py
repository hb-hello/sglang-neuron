# SPDX-License-Identifier: Apache-2.0
"""Exercise both standalone entry points without importing TorchNeuron."""

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from sglang_neuron.models.qwen4.checkpoint_format import expert_compiler_args
from tools.kernels.qwen4_compile import compiler_args, configuration

KERNELS = Path(__file__).resolve().parents[1] / "kernels"


@pytest.mark.parametrize(
    "fp8,target", [(False, "trn3"), (True, "trn3"), (True, "trn2")]
)
@pytest.mark.parametrize(("phase", "tokens"), [("prefill", 128), ("decode", 1)])
def test_dry_run(phase, tokens, fp8, target, tmp_path):
    config = tmp_path / "config.json"
    if fp8:
        fields = vars(configuration(SimpleNamespace(config=None, layers=40)))
        quant = {"quant_method": "fp8", "weight_block_size": [128, 128]}
        config.write_text(
            json.dumps({"text_config": fields, "quantization_config": quant})
        )
    result = subprocess.run(
        [
            sys.executable,
            str(KERNELS / f"qwen4_{phase}_compile.py"),
            "--dry-run",
            "--target",
            target,
            "--layers",
            "40",
            *(["--config", str(config)] if fp8 else []),
        ],
        cwd=tmp_path,
        check=True,
        text=True,
        capture_output=True,
    )
    report = json.loads(result.stdout)
    assert report["target"] == target
    assert report["ok"] and report["dry_run"]
    assert report["tokens"] == tokens and report["phase"] == phase
    assert report["layers"] == 40 and report["tp"] == 8
    # The FP8 PLE table and experts take half the space.
    low, high = (8.4, 8.6) if fp8 else (14, 15)
    assert low < report["parameter_bytes"] / 2**30 < high
    assert list(tmp_path.iterdir()) == ([config] if fp8 else [])


def test_compiler_settings():
    assert "-O2" in compiler_args("decode")
    assert "-O1" in compiler_args("prefill")
    assert not any("mac-threshold" in opt for opt in compiler_args("decode"))


@pytest.mark.parametrize("phase", ["prefill", "decode"])
def test_cast_flag(phase):
    flags = compiler_args(phase)
    cfg = SimpleNamespace(neuron_fp8_target="trn2")
    assert expert_compiler_args(flags, cfg) == flags
    cfg.neuron_checkpoint_format = "fp8"
    opts = [
        a
        for a in expert_compiler_args(flags, cfg)
        if a.startswith("--internal-hlo2tensorizer-options=")
    ]
    assert len(opts) == 1 and "--experimental-unsafe-fp8e4m3fn-as-fp8e4m3" in opts[0]
    assert ("mac-threshold" in opts[0]) == (phase == "prefill")
    cfg.neuron_fp8_target = "trn3"
    assert expert_compiler_args(flags, cfg) == flags


def test_config(tmp_path):
    args = SimpleNamespace(config=None, layers=4)
    fields = vars(configuration(args))
    assert fields["layer_types"] == ["linear_attention"] * 3 + ["full_attention"]
    args.config = tmp_path / "config.json"
    args.config.write_text(json.dumps({"text_config": fields}))
    args.layers = 1
    assert configuration(args).ple_layer_ids == []
    args.layers = 5
    with pytest.raises(ValueError, match="layer count"):
        configuration(args)
