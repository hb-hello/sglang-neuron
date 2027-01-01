# Qwen4-35B-A3B on Neuron (experimental)

Qwen4 targets text generation on Trn2 and Trn3 with TP8, greedy decoding, concurrent requests and
radix prefix caching. The 2,048-token limit includes the prompt and generated tokens. Vision, MTP,
hierarchical caching and disaggregated serving are unsupported.

CPU tests, including a CPU server, and offline compilation have passed. **Full-model
inference on Trainium remains unverified.**

## Prepare the checkpoint

Use the [setup guide](../getting-started/setup-guide.md) with this checkout and SGLang
`43881a7`. Run from the repository root with a local copy of `Qwen/Qwen4-35B-A3B` or
`Qwen/Qwen4-35B-A3B-FP8`.

```bash
python tools/pin_upstream_sources.py --check
python tools/qwen4/prepare_checkpoint.py /models/Qwen4-35B-A3B build/qwen4-text
```

For FP8, substitute `/models/Qwen4-35B-A3B-FP8` as the source. Choose a fresh output directory
for each checkpoint. The tool writes a text-only config and symlinks the weights, so keep the
original checkpoint available.

## Serve

Use `--dtype bfloat16` for both checkpoints and omit `--quantization`. The loader detects FP8
from the prepared config and selects the expert layout for the device.

```bash
SGLANG_NEURON_SAMPLER=greedy python -m sglang.launch_server \
  --model-path build/qwen4-text --dtype bfloat16 \
  --tp-size 8 --context-length 2048 --chunked-prefill-size 128 \
  --max-running-requests 8 --max-total-tokens 16384 \
  --radix-cache-backend neuron-chunk --mamba-radix-cache-strategy extra_buffer \
  --max-mamba-cache-size 168 \
  --disable-overlap-schedule --host 127.0.0.1 --port 30000
```

- **Concurrency.** `--max-running-requests` sets the limit. Decode compiles one graph for each power of
  two up to it, so 8 gives batches of 1, 2, 4 and 8. Prefill runs one request's chunk at a time.
- **Prefix reuse.** `--chunked-prefill-size` is also the reuse interval. It must be whole 128-token KV
  pages. Each complete prompt chunk leaves a snapshot of its GDN and PLE state. A later request with the
  same leading chunks shares their KV pages, copies the snapshot and computes the rest of its prompt.
  Generated tokens are not reused.
- **Memory.** One state slot takes about 8.2 MB per rank and each KV token about 10 KB.
  `--max-mamba-cache-size` counts slots. SGLang reserves five for each running request, and every cached
  chunk holds one. The launch above has 40 for eight requests and 128 for snapshots, enough for one on
  each of its KV pages. `--mamba-max-states-per-path` limits the snapshots kept for one prompt.
  A state tensor cannot exceed 4 GiB, which allows 544 slots.

To serve without prefix caching, replace the two radix options and `--max-mamba-cache-size` with
`--disable-radix-cache`. Requests still run concurrently.

## Verify the BF16 server

On a reference machine with Transformers, Accelerate and enough memory to load the same BF16
checkpoint revision, generate the expected token IDs.

```bash
python tools/qwen4/validate_trn3.py golden.json --reference /models/Qwen4-35B-A3B
```

Copy `golden.json` to the server and run the comparison. It checks eight generated IDs per prompt and
replays the first prompt after the others to check isolation.

```bash
python tools/qwen4/validate_trn3.py golden.json --server http://127.0.0.1:30000
```

FP8 can change greedy token IDs, especially after Trn2 requantization. Use a reference that
reproduces the same weight conversion for exact comparisons.

See [Qwen4 developer checks](../../tools/qwen4/README.md) for CPU tests, sampled checkpoint
validation and offline compilation.
