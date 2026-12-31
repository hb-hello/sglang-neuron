# Qwen4-35B-A3B on Neuron (experimental)

The target is a local BF16 copy of Qwen/Qwen4-35B-A3B. The CPU tests use a miniature checkpoint.
Four-layer Trn3 graphs compile on CPU. The full checkpoint, SGLang launch and hardware execution remain unverified.

## CPU checks

Run from the SGLang-Neuron root with CPU PyTorch, safetensors, pytest and Transformers
with Qwen4 MoE support (tested with Transformers commit ecff27c and PyTorch 2.16.0+cpu).

```bash
OMP_NUM_THREADS=1 python -m pytest -q tools/qwen4
```

The tests compare logits with Transformers, exercise graph capture with the PyTorch AOT eager backend,
simulate TP2 and TP8 reductions, and check the final token after 2,048 tokens of chunked prefill.
The CUDA check runs only when a GPU is available.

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
