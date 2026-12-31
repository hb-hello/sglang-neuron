# SPDX-License-Identifier: Apache-2.0
"""Create a text-only view for SGLang 43881a7, which predates the qwen4_moe alias."""

import argparse
import json
import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from sglang_neuron.models.qwen4.checkpoint_format import uses_fp8


def prepare(source: Path, destination: Path):
    source = source.resolve(strict=True)
    config = json.loads((source / "config.json").read_text())
    text = config["text_config"]
    if config.get("model_type") != "qwen4_moe" or not text.get("num_experts"):
        raise ValueError("expected a Qwen4 MoE composite checkpoint")
    prepare_config(config)
    # Never rewrite the downloaded checkpoint or overwrite an existing view.
    destination.mkdir(parents=True, exist_ok=False)
    for item in source.iterdir():
        if (
            item.is_file()
            and item.name != "config.json"
            and not item.name.startswith(".")
        ):
            (destination / item.name).symlink_to(item)
    (destination / "config.json").write_text(json.dumps(config, indent=2))


def prepare_config(config):
    text = config["text_config"]
    if uses_fp8(config):
        # The Qwen4 graph stores and decodes FP8 weights itself. Keep SGLang
        # from dispatching to its own quantized linear implementations.
        config.pop("quantization_config", None)
        text.pop("quantization_config", None)
        text["neuron_checkpoint_format"] = "fp8"
    # indexer_n_heads makes SGLang select its compressed QSA pool, but our short window
    # uses dense attention. Transformers requires the indexer fields all or none, so
    # stash them all. The model restores budget and ratio for its exactness guard.
    for key in [k for k in text if k.startswith("indexer_")]:
        text["neuron_" + key] = text.pop(key)
    config.update(
        model_type="qwen4_exp",
        architectures=["Qwen4ExpForConditionalGeneration"],
        language_model_only=True,
    )
    text["model_type"] = "qwen4_exp_text"
    # SGLang allocates ShortConvPool and n-gram slots for ple_layer_ids.
    # This batch-one graph owns both buffers and restores the IDs on its private config.
    text["neuron_ple_layer_ids"] = text.pop("ple_layer_ids", [])
    if config.get("vision_config"):
        config["vision_config"]["model_type"] = "qwen4_exp"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    prepare(args.source, args.destination)
