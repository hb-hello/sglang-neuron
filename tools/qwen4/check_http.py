# SPDX-License-Identifier: Apache-2.0
"""Start a local SGLang CPU server on a cpu_fixture directory and verify greedy IDs."""

import argparse
import contextlib
import json
import os
import signal
import socket
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from tools.qwen4.validate_trn3 import compare, generate


def compare_concurrent(url, cases, chunk):
    """Send every prompt at once, then again once the radix tree holds their chunks (``chunk`` 0: no tree)."""
    with ThreadPoolExecutor(len(cases)) as pool:
        for label in ("first", "repeated"):
            results = list(pool.map(lambda case: generate(url, case), cases))
            cached = [result["meta_info"]["cached_tokens"] for result in results]
            for case, result in zip(cases, results):
                if result["output_ids"] != case["output_ids"]:
                    raise AssertionError(
                        f"{label} batch: {len(case['input_ids'])}-token prompt expected "
                        f"{case['output_ids']}, got {result['output_ids']}"
                    )
            print(f"{label} concurrent batch matched, cached tokens {cached}")
    # The last prompt token is always recomputed, for its logits.
    expected = [
        (len(case["input_ids"]) - 1) // chunk * chunk if chunk else 0 for case in cases
    ]
    if cached != expected:
        raise AssertionError(f"expected {expected} cached tokens, got {cached}")


def verify(path, timeout, chunk=128, radix=True, extra=()):
    cases = json.loads((path / "golden.json").read_text())
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    env = dict(
        os.environ,
        SGLANG_PLATFORM="neuron",
        SGLANG_NEURON_CPU_MODE="1",
        TORCH_DEVICE_BACKEND_AUTOLOAD="0",
        SGLANG_NEURON_SAMPLER="greedy",
        HF_HUB_OFFLINE="1",
        OMP_NUM_THREADS="1",
    )
    server = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "sglang.launch_server",
            "--model-path",
            str(path.resolve()),
            "--skip-tokenizer-init",
            "--dtype",
            "bfloat16",
            "--tp-size",
            "1",
            "--context-length",
            "512",
            "--chunked-prefill-size",
            str(chunk),
            "--max-running-requests",
            "8",
            "--max-total-tokens",
            "4096",
            *(
                [
                    "--radix-cache-backend",
                    "neuron-chunk",
                    "--mamba-radix-cache-strategy",
                    "extra_buffer",
                    "--max-mamba-cache-size",
                    "64",
                ]
                if radix
                else ["--disable-radix-cache"]
            ),
            "--disable-overlap-schedule",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            *extra,
        ],
        env=env,
        start_new_session=True,
    )
    try:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if server.poll() is not None:
                raise RuntimeError(
                    f"SGLang exited during startup ({server.returncode})"
                )
            try:
                with urllib.request.urlopen(url + "/health", timeout=2) as response:
                    if response.status == 200:
                        break
            except OSError:
                pass
            time.sleep(1)
        else:
            raise TimeoutError(f"SGLang was not ready after {timeout}s")
        compare_concurrent(url, cases, chunk if radix else 0)
        compare(url, cases)
    finally:
        # The launcher drains and reaps its workers. Signalling them directly
        # makes the process watchdog interpret normal shutdown as a crash.
        server.terminate()
        try:
            server.wait(timeout=30)
        finally:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(server.pid, signal.SIGKILL)
            server.wait()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("--startup-timeout", type=int, default=180)
    parser.add_argument("--chunk", type=int, default=128)
    parser.add_argument("--disable-radix-cache", action="store_true")
    args, extra = parser.parse_known_args()
    verify(
        args.fixture,
        args.startup_timeout,
        args.chunk,
        not args.disable_radix_cache,
        extra,
    )
