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
from pathlib import Path

from tools.qwen4.validate_trn3 import compare


def verify(path, timeout):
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
            "128",
            "--max-running-requests",
            "1",
            "--max-total-tokens",
            "2048",
            "--disable-radix-cache",
            "--disable-overlap-schedule",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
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
    args = parser.parse_args()
    verify(args.fixture, args.startup_timeout)
