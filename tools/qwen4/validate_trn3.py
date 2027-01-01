# SPDX-License-Identifier: Apache-2.0
"""Generate golden token IDs on a reference machine, then compare a running SGLang server."""

import argparse
import json
import urllib.request
from pathlib import Path

PROMPTS = (
    "The capital of France is",
    "Write a Python function to add two numbers.\n",
    "一加一等于",
)


def reference(path):
    import torch
    from transformers import AutoTokenizer, Qwen4MoeForConditionalGeneration

    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = Qwen4MoeForConditionalGeneration.from_pretrained(
        path,
        local_files_only=True,
        dtype=torch.bfloat16,
        device_map="auto",
        attn_implementation="eager",
    ).eval()
    cases = []
    with torch.inference_mode():
        for prompt in PROMPTS:
            tokens = tokenizer.encode(
                prompt, add_special_tokens=False, return_tensors="pt"
            ).to(model.device)
            start = tokens.size(1)
            # Recompute each prefix independently of the candidate's recurrent cache.
            for _ in range(8):
                logits = model(
                    input_ids=tokens, use_cache=False, logits_to_keep=1
                ).logits
                tokens = torch.cat(
                    (tokens, logits[:, -1].argmax(-1, keepdim=True).to(tokens.device)),
                    1,
                )
            cases.append(
                {
                    "input_ids": tokens[0, :start].tolist(),
                    "output_ids": tokens[0, start:].tolist(),
                }
            )
    return cases


def generate(url, case):
    payload = {
        "input_ids": case["input_ids"],
        "sampling_params": {
            "temperature": 0,
            "max_new_tokens": len(case["output_ids"]),
            "ignore_eos": True,
        },
    }
    request = urllib.request.Request(
        url.rstrip("/") + "/generate",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=600) as response:
        return json.load(response)


def compare(url, cases):
    if not cases:
        raise ValueError("no reference cases")
    # Replay the first request after unrelated prompts to catch stale state.
    for i, case in enumerate([*cases, cases[0]]):
        expected = case["output_ids"]
        actual = generate(url, case)["output_ids"]
        if actual != expected:
            raise AssertionError(f"request {i} expected {expected}, got {actual}")
        print(f"request {i} matched all {len(expected)} tokens")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--reference", help="local Transformers checkpoint directory")
    mode.add_argument("--server", help="SGLang base URL")
    args = parser.parse_args()
    if args.reference:
        args.cases.write_text(json.dumps(reference(args.reference), indent=2) + "\n")
    else:
        compare(args.server, json.loads(args.cases.read_text()))
