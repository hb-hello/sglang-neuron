# SPDX-License-Identifier: Apache-2.0
"""Checkpoint storage format. Both formats compute in BF16."""

import math

BLOCK = 128


def scale_step(size):
    """Channels per stored scale on one rank. TP shards can be narrower than a checkpoint block."""
    return math.gcd(size, BLOCK)


def check_fp8_target(family):
    if family not in ("trn2", "trn3"):
        raise ValueError(f"unsupported Qwen4 FP8 target {family}")
    return family


def row_scaled(config):
    return (
        getattr(config, "neuron_checkpoint_format", None) == "fp8"
        and check_fp8_target(getattr(config, "neuron_fp8_target", "trn3")) == "trn2"
    )


def expert_compiler_args(args, config):
    if not row_scaled(config):
        return args
    # Only expert codes use native casts. Their loader bounds magnitudes to
    # 240, where E4M3 and E4M3FN agree. PLE uses integer decoding.
    option = "--experimental-unsafe-fp8e4m3fn-as-fp8e4m3"
    prefix = "--internal-hlo2tensorizer-options="
    if any(a.startswith(prefix) for a in args):
        return [a + " " + option if a.startswith(prefix) else a for a in args]
    return [*args, prefix + option]


def uses_fp8(config):
    text = config.get("text_config", config)
    found = text.get("neuron_checkpoint_format")
    if found not in (None, "fp8"):
        raise ValueError(f"unsupported Qwen4 checkpoint format {found}")
    for section in (config, text):
        quant = section.get("quantization_config")
        if quant is None:
            continue
        if (
            not isinstance(quant, dict)
            or quant.get("quant_method") != "fp8"
            or quant.get("weight_block_size") != [BLOCK, BLOCK]
            or quant.get("weight_per_tensor", False)
            or quant.get("activation_scheme", "dynamic") != "dynamic"
        ):
            raise ValueError(
                "Qwen4 supports BF16 or FP8 with 128x128 weight blocks and dynamic activations"
            )
        found = "fp8"
    return found == "fp8"
