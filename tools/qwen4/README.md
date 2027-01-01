# Qwen4 developer checks

Run these commands from the repository root. For checkpoint preparation and serving, see the
[Qwen4 recipe](../../docs/model-recipes/qwen4.md).

## CPU tests

Use CPU PyTorch, safetensors, pytest and Transformers with Qwen4 MoE support
(tested with Transformers commit `ecff27c` and PyTorch 2.16.0+cpu).

```bash
OMP_NUM_THREADS=1 python -m pytest -q tools/qwen4/tests
```

The tests compare logits with Transformers, exercise graph capture with the PyTorch AOT eager backend,
and simulate TP2 and TP8 reductions. The miniature BF16, Trn2 FP8 and Trn3 FP8 cases each exercise
TP8 prefill and decode, plus separate single-rank checks for 2,048-token prefill and 32 decode steps.
Transformers scores the generated token prefixes. Each selected token must have the maximum
reference logit, allowing exact BF16 ties. The tests also compare the final live state with an
unchunked pass. These CPU checks simulate the storage layouts and rank reductions only.
State tests also compare one-shot, arbitrary chunk and single-token execution and check padding against
unpadded resident state. They interleave requests of different lengths, reuse a finished request's slot
and pages, and branch two requests from one cached prefix, then compare each with an isolated run. They
exercise the boundaries around 64, 128 and 2,048 tokens and reject invalid model settings.
`test_state_pool.py` checks that PLE history follows GDN state through slot copies, clears and memory
accounting. It needs the SGLang CPU environment below and gives its command.
The CUDA check runs only when a GPU is available.

## Real checkpoint checks

The tools fetch byte ranges from pinned Hugging Face revisions. Use `--cache DIR` to override
`build/qwen4-checkpoints` or `--offline` to require cached data. The cache contains partial
weights and cannot serve as a model directory.

```bash
export OMP_NUM_THREADS=1
for precision in bf16 fp8; do
    python -m tools.qwen4.check_checkpoint --precision "$precision"
    python -m tools.qwen4.check_components --precision "$precision" --tp 8
done
```

- `check_checkpoint` checks config, shard headers, tensor ranges, scales and PLE hash buffers.
  It assembles TP1 and TP8 weights on the meta device. Add `--target trn2` for row-scaled FP8.
  Header checks cannot detect corruption in unread weights.
- `check_components` compares GDN, attention and eight routed experts with Transformers.
  Select a subset with `--components gdn attention moe`. The FP8 run also compares Trn2
  requantization against an independent full-row reference. Both precisions cache about 330 MiB.
- `check_ple` checks hash IDs, selected embedding rows, gating and convolution.
- `check_layer` compares layer 0 prefill and decode with Transformers, including all 256 experts.
  It reads about 1.6 GiB for BF16 or 0.9 GiB for FP8, plus 0.75 GiB temporary space for FP8.
  The FP8 layer check uses the original block scales.

```bash
python -m tools.qwen4.check_ple --precision fp8
python -m tools.qwen4.check_layer --precision fp8
```

### GDN numerical stability

Keep the block triangular inverse in the 64-token delta rule. With the pinned BF16 weights,
344 of 960 GDN heads across the 30 linear-attention layers had a decay-only half-life of
at least 64 tokens when the input projection was set to zero. This estimate uses
`log(2) / (exp(A_log) * softplus(dt_bias))`. The input projection and delta updates
change how much information survives on a real sequence.

In a CPU spot check with layer 0 BF16 projections, the previous repeated-squaring
implementation produced a maximum absolute recurrent-state error of 2.32 × 10²⁰ for
128 copies of token 17. The block inverse reduced that error to 2.68 × 10⁻⁷. Both used
FP32 recurrence arithmetic and were compared against a token-by-token FP64 recurrence
on the same projected inputs. A varied 128-token English paragraph also triggered the failure.

## SGLang CPU server

Generate miniature fixtures with the CPU Transformers environment. Choose new directories.

```bash
OMP_NUM_THREADS=1 python -m tools.qwen4.cpu_fixture build/qwen4-http
OMP_NUM_THREADS=1 python -m tools.qwen4.cpu_fixture build/qwen4-http-fp8 --fp8
```

From the same checkout in the SGLang 43881a7 serving environment with this plugin installed, run

```bash
python -m tools.qwen4.check_http build/qwen4-http
python -m tools.qwen4.check_http build/qwen4-http-fp8
```

The tool launches a TP1 CPU server on an ephemeral loopback port with prefix caching and up to eight
running requests. It sends all eight prompts at once, sends them again once their chunks are cached,
then sends them one by one. Each response must match the fixture's four greedy token IDs, and the
second batch must reuse every whole cached chunk. Four prompts share one 128-token prefix.
Token IDs bypass the tokenizer. Use `--chunk 256` to check another reuse interval and
`--disable-radix-cache` to check concurrency alone. Other options go to the server.
Set `--startup-timeout` in seconds for slow hosts.

## Offline compilation

Use the Neuron SDK 2.34.1 environment with Python 3.14, PyTorch 2.14 and safetensors.
The tools compile rank zero with synthetic weights and a fake TP group. The four-layer graph
covers PLE, three GDN blocks, attention and the local LM head. It includes collectives but
does not execute them or run inference.

```bash
python tools/kernels/qwen4_decode_compile.py --layers 4 --tp 8 --context 2048
python tools/kernels/qwen4_prefill_compile.py --layers 4 --tp 8 --context 2048 --tokens 128
```

For Podman, run either script inside the matching serving image with the repository mounted.
For example, the following writes only the compiler cache to the mounted build directory.

```bash
mkdir -p build/qwen4-neff
podman run --rm -v "$PWD:/work/qwen4:ro" -v "$PWD/build/qwen4-neff:/cache:rw" \
  -w /work/qwen4 --entrypoint python \
  public.ecr.aws/neuron/pytorch-inference-sglang-neuron:0.2.0-neuronx-py314-sdk2.34.1-ubuntu26.04 \
  tools/kernels/qwen4_decode_compile.py --cache-root /cache
```

The decode graph takes `--batch` requests, 8 by default. `--slots`, `--pages` and `--page` size the
pools. The defaults are Trn3 and BF16. Use the original checkpoint config to select FP8.
Pass `--layers 40` for full depth or `--dry-run` to check shapes and parameter size
with CPU PyTorch alone. A dry run produces no NEFF.

```bash
python tools/kernels/qwen4_decode_compile.py --target trn2 --config /models/Qwen4-35B-A3B-FP8/config.json
python tools/kernels/qwen4_prefill_compile.py --target trn2 --config /models/Qwen4-35B-A3B-FP8/config.json --tokens 16
```

A four-layer FP8 prefill compile peaked at about 15 GiB of host memory and took 11 minutes on two cores.
Add `--dry-run` to check shapes and per-rank parameter size on CPU PyTorch without the SDK.
A dry run produces no NEFF.

The final JSON line reports the target, elapsed compilation time including graph capture, cache key,
executable size and matching NEFF paths under `build/qwen4-neff` or `--cache-root`. Repeated calls
can use the cache. The serving graph also includes a sampler and may require its own compilation.
