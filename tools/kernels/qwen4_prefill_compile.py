# SPDX-License-Identifier: Apache-2.0
"""Compile the Qwen4 prefill graph for Trn2 or Trn3 without a device."""

from qwen4_compile import main

if __name__ == "__main__":
    raise SystemExit(main("prefill"))
