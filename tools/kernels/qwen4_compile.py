# SPDX-License-Identifier: Apache-2.0
"""Device-free Qwen4-35B-A3B BF16 graph compilation for one TP rank."""

import argparse
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]


def configuration(args):
    if args.config:
        raw = json.loads(args.config.read_text())
        fields = raw.get("text_config", raw)
        from sglang_neuron.models.qwen4.checkpoint_format import uses_fp8

        if uses_fp8(raw):  # The PLE table and experts keep FP8 storage.
            fields["neuron_checkpoint_format"] = "fp8"
            fields["neuron_fp8_target"] = getattr(args, "target", "trn3")
    else:
        fields = {
            "vocab_size": 248320,
            "hidden_size": 2048,
            "num_hidden_layers": 40,
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 32,
            "linear_conv_kernel_dim": 4,
            "moe_intermediate_size": 512,
            "shared_expert_intermediate_size": 512,
            "num_experts": 256,
            "num_experts_per_tok": 8,
            "hc_count": 4,
            "hc_lowrank": 256,
            "ple_layer_ids": [2],
            "ple_embed_dim": 2048,
            "ple_conv_kernel_size": 4,
            "ngram_size": 3,
            "heads_per_ngram": 8,
            "ngram_vocab_size_base": 10000000,
            "make_ngram_vocab_size_divisible_by": 512,
            "eos_token_id": 248044,
            "output_gate_type": "sigmoid",
            "indexer_budget": 2048,
            "indexer_compress_ratio": 4,
            "max_position_embeddings": 1048576,
            "attention_bias": False,
            "tie_word_embeddings": False,
            "hidden_act": "silu",
            "rms_norm_eps": 1e-6,
            "rope_parameters": {"rope_theta": 10000000, "partial_rotary_factor": 0.25},
            "layer_types": ["linear_attention"] * 3 + ["full_attention"],
        }
        fields["layer_types"] *= 10
    if not 1 <= args.layers <= fields["num_hidden_layers"]:
        raise ValueError("layer count outside the checkpoint")
    fields["num_hidden_layers"] = args.layers
    fields["layer_types"] = fields["layer_types"][: args.layers]
    fields["ple_layer_ids"] = [i for i in fields["ple_layer_ids"] if i <= args.layers]
    return SimpleNamespace(**fields)


def compiler_args(phase):
    # graph_runner.COMPILER_ARGS with ModelHost's greedy decode adjustment.
    from sglang_neuron.serving_policy import SCRATCHPAD_PAGE_MB

    flags = ["--auto-cast=none", "--verbose=35"]
    if phase == "decode":
        flags.append("-O2")
    else:
        flags.extend(
            ["-O1", "--internal-hlo2tensorizer-options=--modular-flow-mac-threshold=10"]
        )
    return flags + [
        "--internal-backend-options=--enable-verifier=false",
        f"--hbm-scratchpad-page-size={SCRATCHPAD_PAGE_MB}",
    ]


def build(args, group=None):
    import torch

    from sglang_neuron.models.qwen4.graph import Graph

    with torch.device("meta"):
        graph = (
            Graph(configuration(args), args.context, args.tp, group).bfloat16().eval()
        )
    return graph


def compile_graph(args, report):
    import torch
    import torch.distributed as dist
    import torch.testing._internal.distributed.fake_pg  # registers fake backend
    import torch_neuronx
    from torch_neuronx.compiler import compile_only

    from sglang_neuron.backend import stack
    from sglang_neuron.models.qwen4.checkpoint_format import expert_compiler_args
    from tools.qwen4.pools import allocate

    flags = expert_compiler_args(compiler_args(args.phase), configuration(args))
    dist.init_process_group("fake", store=dist.HashStore(), rank=0, world_size=args.tp)
    try:
        group = dist.group.WORLD
        stack.register_mesh(group.group_name, [list(range(args.tp))])
        with (
            torch.no_grad(),
            compile_only(),
            stack.compile_scope(flags),
        ):
            if (
                stack.normalize_target_family(stack.get_platform_target())
                != args.target
            ):
                raise RuntimeError(f"expected a {args.target} compiler target")
            graph = build(args, group if args.tp > 1 else None)
            # Parameters and persistent state are inputs. Keep the actual small PLE hash constants.
            device = torch.device("neuron", 0)
            graph._apply(
                lambda t: (
                    torch.empty_like(t, device=device) if t.is_meta else t.to(device)
                )
            )
            allocate(graph, args.slots, args.pages, args.page, device=device)

            def integers(*shape, dtype=torch.long):
                return torch.empty(shape, dtype=dtype, device=device)

            tokens = args.batch * args.tokens
            pages = {
                "block_table_tensor": integers(
                    args.batch, args.context // args.page, dtype=torch.int32
                ),
                "slot_mapping": integers(tokens),
            }
            inputs = (
                integers(tokens, dtype=torch.int32),
                integers(tokens),
                {"layers.0.self_attn": pages},
                integers(args.batch),
                integers(1, dtype=torch.int32),
                integers(args.batch),
                # Prefill also writes the chunk's snapshot.
                integers(args.batch + (args.phase == "prefill")),
            )
            start = time.monotonic()
            compiled = torch.compile(
                graph,
                backend="neuron",
                fullgraph=True,
                dynamic=False,
                options={"fallback_execution": False},
            )
            result = compiled(*inputs)
            torch.neuron.synchronize()
            artifact = result._neff_artifact
            key, binary, *_ = torch_neuronx._C.get_neff_info(artifact.cache_key)
            if not binary or (args.tp > 1 and not artifact.has_collectives):
                raise RuntimeError("missing executable or TP collectives")
            report.update(
                compile_s=round(time.monotonic() - start, 2),
                cache_key=key,
                neff_bytes=len(binary),
                target=artifact.target or stack.get_platform_target(),
                collectives=artifact.has_collectives,
                neffs=[str(p) for p in args.cache_root.rglob(f"{key}.neff")],
            )
    finally:
        dist.destroy_process_group()


def main(phase, argv=None):
    parser = argparse.ArgumentParser(
        description=f"Compile Qwen4 {phase} with synthetic weights."
    )
    parser.add_argument("--target", choices=("trn2", "trn3"), default="trn3")
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--tp", type=int, default=8)
    parser.add_argument("--context", type=int, default=2048)
    parser.add_argument("--config", type=Path, help="optional local config.json")
    parser.add_argument(
        "--cache-root", type=Path, default=ROOT / "build" / "qwen4-neff"
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="only check shapes on PyTorch meta"
    )
    parser.add_argument("--page", type=int, default=128)
    parser.add_argument("--pages", type=int, default=128, help="KV pool pages")
    parser.add_argument("--slots", type=int, default=128, help="state pool slots")
    if phase == "prefill":
        parser.add_argument("--tokens", type=int, default=128)
        parser.set_defaults(batch=1)
    else:
        parser.add_argument("--batch", type=int, default=8)
        parser.set_defaults(tokens=1)
    args = parser.parse_args(argv)
    args.phase = phase
    if args.tp < 1 or not 1 <= args.tokens <= args.context <= 2048:
        parser.error("require positive TP and 1 <= tokens <= context <= 2048")
    if args.context % args.page or args.batch < 1:
        parser.error("require a context of whole pages and a positive batch")
    sys.path.insert(0, str(ROOT))
    args.cache_root = args.cache_root.resolve()
    report = {
        "phase": phase,
        "target": args.target,
        "layers": args.layers,
        "tp": args.tp,
        "context": args.context,
        "tokens": args.tokens,
        "batch": args.batch,
        "dry_run": args.dry_run,
    }
    try:
        if args.dry_run:
            os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
            graph = build(args)
            report["parameter_bytes"] = sum(
                t.numel() * t.element_size() for t in graph.parameters()
            )
        else:
            os.environ.update(
                TORCH_NEURONX_COMPILE_ONLY="1",
                NEURON_RT_FAKE_INSTANCE_TYPE=f"{args.target}.48xlarge",
                NEURON_LOGICAL_NC_CONFIG="2",
                SGLANG_NEURON_CPU_MODE="0",
                TORCH_NEURONX_VOCAB_SHARDING_SPMD_DISABLE="1",
                TORCH_NEURONX_NEFF_CACHE_DIR=str(args.cache_root / "neff"),
                TORCH_NEURONX_NEFF_LOCAL_CACHE_DIR=str(args.cache_root / "local"),
            )
            os.environ.setdefault("NEURON_RT_DBG_ZEROCOPY", "0")
            compile_graph(args, report)
    except Exception as exc:
        print(json.dumps({**report, "ok": False, "error": str(exc)[:3000]}))
        raise
    print(json.dumps({**report, "ok": True}))
    return 0
