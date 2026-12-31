# SPDX-License-Identifier: Apache-2.0
"""Exercise both standalone entry points without importing TorchNeuron."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from tools.kernels.qwen4_compile import compiler_args, configuration

KERNELS = Path(__file__).resolve().parents[1] / "kernels"


@pytest.mark.parametrize(("phase", "tokens"), [("prefill", 128), ("decode", 1)])
def test_dry_run(phase, tokens, tmp_path):
    result = subprocess.run(
        [
            sys.executable,
            str(KERNELS / f"qwen4_{phase}_compile.py"),
            "--dry-run",
            "--layers",
            "40",
        ],
        cwd=tmp_path,
        check=True,
        text=True,
        capture_output=True,
    )
    report = json.loads(result.stdout)
    assert report["ok"] and report["dry_run"]
    assert report["tokens"] == tokens and report["phase"] == phase
    assert report["layers"] == 40 and report["tp"] == 8
    assert 14 < report["parameter_bytes"] / 2**30 < 15
    assert not list(tmp_path.iterdir())


def test_compiler_settings():
    assert "-O2" in compiler_args("decode")
    assert "-O1" in compiler_args("prefill")
    assert not any("mac-threshold" in opt for opt in compiler_args("decode"))


def test_config(tmp_path):
    from types import SimpleNamespace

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
