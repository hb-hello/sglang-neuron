# Qwen4-35B-A3B on Neuron (experimental)

Use a local copy of `Qwen/Qwen4-35B-A3B` or `Qwen/Qwen4-35B-A3B-FP8`. Both compute in BF16.
For FP8, the server selects the routed expert format from the Neuron target at load time.
The checkpoint on disk stays unchanged.

| Storage | TP8 parameters per rank | Routed experts |
| --- | ---: | --- |
| BF16 | 14.60 GiB | BF16 |
| FP8 on Trn3 | 8.47 GiB | Original E4M3FN bytes and FP32 scales per 128 × 128 block |
| FP8 on Trn2 | 8.55 GiB | Requantized E4M3 bytes and FP32 scales per output row |

These estimates exclude state, scratch space and runtime overhead. On Trn2 the loader expands each
expert projection in FP32 and follows vLLM-Neuron PR #296 by scaling each row to a maximum magnitude
of 240. A zero row uses scale 1. Each rank reads full down-projection rows before slicing so all
ranks agree on the scales. This adds CPU work and can change greedy token IDs. Only the Trn2 FP8
graph enables the compiler's E4M3FN-to-E4M3 conversion option. Its native casts see only bounded
expert codes. Both targets keep the original PLE bytes and scalar scale, using integer decoding
for the full E4M3FN range.

The graph decodes only selected rows and routed experts. TP splits every expert's intermediate
channels across ranks. The loader transposes FP8 down projections to avoid a compiler scheduling
stall. Matrix products use BF16. Hardware throughput and full-model accuracy remain unverified.

The offline unit tests use a miniature checkpoint.
Four-layer Trn3 graphs compile on CPU. Trn2 FP8 offline checks use TP8 and 16-token prefill.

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

The FP8 component check feeds raw expert tensors and scales through the production loader.
It verifies every rank against an independent dequantization of each full matrix, including
the TP8 case where adjacent 64-channel slices share one scale block. The stored codes and scales
must decode to exactly those BF16 slices on Trn3. The Trn2 check compares against independent
full-row requantization before TP slicing and reports the relative L2 change in MoE output.
Use `--target trn2` with `check_checkpoint` to validate the row-scaled layout from metadata.

### Check a complete decoder layer and PLE on CPU

These TP1 checks use the same cache and support `--offline` after the first run.

```bash
OMP_NUM_THREADS=1 python -m tools.qwen4.check_ple
OMP_NUM_THREADS=1 python -m tools.qwen4.check_layer
OMP_NUM_THREADS=1 python -m tools.qwen4.check_ple --precision fp8
OMP_NUM_THREADS=1 python -m tools.qwen4.check_layer --precision fp8
```

The PLE check compares layer 1 hash IDs and the output after lookup, gating and convolution.
It loads 64 distinct embedding rows on demand, with an EOS inside a chunk and a final decode step.
For FP8 it also checks assembly of the sampled rows at TP1 and TP8, then decodes the raw codes in the lookup.
The layer check reads all layer 0 weights including 256 routed experts (about 1.6 GiB for
BF16 or 0.9 GiB for FP8, plus 0.75 GiB temporary space for FP8). It checks every FP8 expert
projection against an independent block-scale expansion and rounds to BF16 before comparison.
Our layer then decodes the stored codes while Transformers uses the expanded weights.
It runs on real embedding rows in FP32 and shares all other weights between implementations.
It compares both hyper-connection mixers, GDN, MoE and final residual streams against a single
Transformers forward pass. The candidate runs seven prefill tokens and one decode token.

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

### Check the SGLang CPU server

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

The tool launches a TP1 CPU server on an ephemeral loopback port, waits for health, compares
four greedy token IDs per request with the fixture and stops the server. The three prompts include
a 131-token input that crosses the 128-token prefill boundary. It repeats the first request after
the other two. Token IDs bypass the tokenizer. Set `--startup-timeout` in seconds for slow hosts.

## Compile for Trn2 or Trn3 without hardware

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
Use `--config /path/to/config.json` with the original BF16 or FP8 checkpoint config, or `--layers 40` for the full depth.
The defaults are Trn3 and BF16. For Trn2 FP8 use the same config as for Trn3.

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

## First hardware run

Use the project's Neuron environment with this checkout installed and SGLang **43881a7**.
The pinned SGLang recognizes the older Qwen4Exp name. The preparation command creates a new directory
with an adapted config (including language_model_only) and symlinks to the original checkpoint files.
Keep the source available. For FP8 use `/models/Qwen4-35B-A3B-FP8` as the preparation input
and choose a fresh destination. Keep `--dtype bfloat16` and omit `--quantization`. The prepared
view records the input format so the Qwen4 model keeps the PLE table and experts in FP8. The following is a proposed validation command.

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
generate expected greedy IDs. Use the same model revision on both machines. For the FP8 path, a matching reference must
dequantize the same FP8 weights to BF16 before inference. For Trn2 the reference must also reproduce
the row requantization in FP32 before rounding to BF16. The BF16 release and native FP8
inference can give different greedy IDs.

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
  are replicated. The TP8 parameter estimate is 14.6 GiB per rank for BF16 or 8.47–8.55 GiB for FP8 before state and compiler workspace.
* The initial graph uses PyTorch operations throughout. Check Neuron lowering, peak memory, state
  writeback, collective behavior and greedy IDs before tuning or substituting NKI kernels.
