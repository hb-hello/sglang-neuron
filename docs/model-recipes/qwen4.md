# Qwen4-35B-A3B on Neuron (experimental)

The target is a local BF16 copy of Qwen/Qwen4-35B-A3B. The offline unit tests use a miniature checkpoint.
Four-layer Trn3 graphs compile on CPU. Full-model serving and hardware execution remain unverified.

## CPU checks

Run from the SGLang-Neuron root with CPU PyTorch, safetensors, pytest and Transformers
with Qwen4 MoE support (tested with Transformers commit ecff27c and PyTorch 2.16.0+cpu).

```bash
OMP_NUM_THREADS=1 python -m pytest -q tools/qwen4
```

The tests compare logits with Transformers, exercise graph capture with the PyTorch AOT eager backend,
simulate TP2 and TP8 reductions, and check the final token after 2,048 tokens of chunked prefill.
State tests also compare one-shot, arbitrary chunk and single-token execution, check padding against
unpadded resident state, and replay a request after another prompt. They exercise the boundaries
around 64, 128 and 2,048 tokens and reject invalid launch and model settings.
The CUDA check runs only when a GPU is available.

### Check real checkpoint metadata and selected weights

Run these optional checks from the repository root. The first run reads pinned public Hugging Face
revisions using byte ranges. Both commands accept `--cache DIR` (default `build/qwen4-checkpoints`)
and `--offline` to require cached data. The cache is private to these tools and cannot serve as a model directory.

```bash
export OMP_NUM_THREADS=1
for precision in bf16 fp8; do
    python -m tools.qwen4.check_checkpoint --precision "$precision"
    python -m tools.qwen4.check_components --precision "$precision" --tp 8
done
```

- `check_checkpoint` checks config against the compiler defaults, the complete index against all
  33 shard headers, tensor byte spans, remote file lengths and total payload size. It reads the three
  PLE hash buffers and, for FP8, the scalar PLE scale. It checks expert block scale shapes and
  exercises weight assembly on the meta device at every rank of TP1 and TP8. Vision, MTP and the
  short-context indexer weights are excluded from assembly. Header validation cannot detect corruption
  inside unread tensor data.
- `check_components` runs TP1 or TP8 with synthetic hidden states and real weights in FP32 on CPU.
  Use `--components gdn attention moe` to select a subset. Layer 0 GDN and layer 3 attention each
  compare a 129-token prefill and a 63 + 65 + 1 split against Transformers. The MoE check uses
  the Transformers router to select eight layer 0 experts for one input, then compares their summed
  TP outputs with Transformers. It omits the shared expert. The two precision runs together cache
  about 330 MiB.
- `python -m tools.qwen4.fetch_tensors` caches the index and headers. Optional positional arguments
  are complete tensor names. Each range is limited to 64 MiB.

The FP8 checks simulate dequantized shapes and unpack sampled FP8 experts using their 128 × 128
block scales. Production inference still requires BF16. Hardware execution and full-model accuracy
need separate verification.

### Check a complete BF16 layer and PLE on CPU

These TP1 checks use the same cache and support `--offline` after the first run.

```bash
OMP_NUM_THREADS=1 python -m tools.qwen4.check_ple
OMP_NUM_THREADS=1 python -m tools.qwen4.check_layer
```

The PLE check compares layer 1 hash IDs and the output after lookup, gating and convolution.
It loads 64 distinct embedding rows on demand, with an EOS inside a chunk and a final decode step.
The layer check reads all layer 0 weights including 256 routed experts (about 1.6 GiB on disk).
It runs on real embedding rows in FP32 and shares the weight storage between implementations.
It compares both hyper-connection mixers, GDN, MoE and final residual streams against a single
Transformers forward pass. The candidate runs seven prefill tokens and one decode token.

### Check the SGLang CPU server

Generate the miniature BF16 fixture once with the CPU Transformers environment. Choose a new directory.

```bash
OMP_NUM_THREADS=1 python -m tools.qwen4.cpu_fixture build/qwen4-http
```

From the same checkout in the SGLang 43881a7 serving environment with this plugin installed, run

```bash
python -m tools.qwen4.check_http build/qwen4-http
```

The tool launches a TP1 CPU server on an ephemeral loopback port, waits for health, compares
four greedy token IDs per request with the fixture and stops the server. The three prompts include
a 131-token input that crosses the 128-token prefill boundary. It repeats the first request after
the other two. Token IDs bypass the tokenizer. Set `--startup-timeout` in seconds for slow hosts.

## Compile for Trn3 without hardware

Run from the checkout root with the Neuron SDK 2.34.1 versions of torch-neuronx, neuronx-cc,
NKI and the runtime libraries. The scripts use Python 3.14, PyTorch 2.14 and safetensors.
They set device-free mode before importing TorchNeuron. They need neither a checkpoint nor SGLang.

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

Both tools compile the BF16 model through the local LM head with a fake process group for rank zero.
The TP reductions are part of the compiled program. No communication, sampling or inference runs.
The first four layers include PLE, three GDN blocks and one attention block.
Use `--config /path/to/config.json` to supply local dimensions, or `--layers 40` for the full depth.
Add `--dry-run` to check shapes and per-rank parameter size on CPU PyTorch without the SDK.
A dry run produces no NEFF.

The final JSON line reports the target, elapsed compilation time including graph capture, cache key,
executable size and matching NEFF paths under `build/qwen4-neff` or `--cache-root`. Repeated calls
can use the cache. The serving graph also includes a sampler and may require its own compilation.

## First Trn3 run

Use the project's Neuron environment with this checkout installed and SGLang **43881a7**.
The pinned SGLang recognizes the older Qwen4Exp name. The preparation command creates a new directory
with an adapted config (including language_model_only) and symlinks to the original checkpoint files.
Keep the source available. The following is a proposed validation command.

```bash
python tools/pin_upstream_sources.py --check
python tools/qwen4/prepare_checkpoint.py /models/Qwen4-35B-A3B build/qwen4-text
SGLANG_NEURON_SAMPLER=greedy python -m sglang.launch_server \
  --model-path build/qwen4-text --dtype bfloat16 \
  --tp-size 8 --context-length 2048 --chunked-prefill-size 128 \
  --max-running-requests 1 --max-total-tokens 4096 --disable-radix-cache \
  --disable-overlap-schedule --host 127.0.0.1 --port 30000
```

On a reference machine with Transformers, Accelerate and enough memory for the full BF16 checkpoint,
generate expected greedy IDs. Use the same model revision on both machines.

```bash
python tools/qwen4/validate_trn3.py golden.json --reference /models/Qwen4-35B-A3B
```

Copy golden.json to the server and run the comparison. It checks eight generated IDs per prompt and
replays the first prompt after the others to check isolation.

```bash
python tools/qwen4/validate_trn3.py golden.json --server http://127.0.0.1:30000
```

## Implementation boundaries

* One resident sequence. The two compiled shapes share graph buffers for dense KV, GDN memory,
  convolution tails and PLE history. Position zero starts a new sequence. The scheduler's hybrid
  allocator also reserves state slots. This path cannot restore a partially processed request from
  a pool slot. Keep prefix reuse, concurrent requests, speculative decoding and disaggregation off.
* The 2,048-token cap includes generation. The block indexer covers every causal key at this length.
  Longer windows require sparse QSA. Vision and MTP weights are skipped.
* Attention and GDN split by head, replicating KV heads when needed. Experts split by intermediate
  width. The LM head and PLE split by row. Token embeddings, shared experts and hyper-connections
  are replicated. The TP8 parameter estimate is 14.6 GiB per rank before state and compiler workspace.
* The initial graph uses PyTorch operations throughout. Check Neuron lowering, peak memory, state
  writeback, collective behavior and greedy IDs before tuning or substituting NKI kernels.
