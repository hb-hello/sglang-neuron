# SPDX-License-Identifier: Apache-2.0
"""Compare layer 1 PLE with Transformers using individual rows of the real BF16 or FP8 table."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors.torch import save_file
from transformers.models.qwen4_moe import modeling_qwen4_moe as hf

from sglang_neuron.models.qwen4.model import PLE
from sglang_neuron.models.qwen4.weights import Checkpoint
from tools.qwen4.check_checkpoint import PREFIX, validate_config, validate_headers
from tools.qwen4.check_components import compare
from tools.qwen4.fetch_tensors import Snapshot, arguments


class SelectedRows(torch.nn.Module):
    """Stand in for a 40 GB embedding table, recording every requested global row."""

    def __init__(self, snapshot, base):
        super().__init__()
        self.snapshot = snapshot
        self.base = base
        self.rows = snapshot.tensors[base + "shard_0.weight"]["shape"][0]
        self.ids = []
        self.values = {}
        self.raw = {}
        self.scale = (
            snapshot.tensor(base + "weight_scale")
            if snapshot.precision == "fp8"
            else None
        )
        # Transformers consults weight.device before the embedding call.
        self.register_buffer("weight", torch.empty(0), persistent=False)

    def forward(self, ids):
        self.ids.append(ids.reshape(-1, ids.size(-1)))
        for index in ids.unique().tolist():
            if index not in self.values:
                part, row = divmod(index, self.rows)
                key = f"{self.base}shard_{part}.weight"
                value = self.snapshot.tensor(key, row=row)
                if self.scale is not None:
                    self.raw[index] = value
                    value = (value.float() * self.scale.float()).bfloat16()
                self.values[index] = value.float()
        return torch.stack([self.values[i] for i in ids.flatten().tolist()]).view(
            *ids.shape, -1
        )

    def reload_fp8(self):
        # Repack the sampled rows as eight small physical parts so the production loader
        # can assemble them without materializing the whole PLE table. Later calls return
        # the loaded codes for the candidate to decode.
        ids = sorted(self.raw)
        packed = torch.stack([self.raw[i] for i in ids])
        parts = 8
        if len(ids) % parts:
            raise ValueError("expected an even split of PLE rows")
        tensors = {self.base + "weight_scale": self.scale}
        for j, part in enumerate(packed.chunk(parts)):
            tensors[f"{self.base}shard_{j}.weight"] = part
        with TemporaryDirectory() as directory:
            path = Path(directory)
            save_file(tensors, path / "model.safetensors")
            (path / "config.json").write_text(json.dumps(self.snapshot.config))
            ckpt = Checkpoint(path)
            name = self.base.removeprefix("model.language_model.") + "weight"
            for tp in (1, 8):
                loaded = torch.cat(
                    [ckpt.table(name, len(ids) // tp, r, tp) for r in range(tp)]
                )
                if not torch.equal(loaded, packed.view(torch.uint8)):
                    raise ValueError(f"TP{tp}: loaded PLE codes differ")
            self.values = dict(zip(ids, loaded))
            return ckpt.ple_scale(name)


@torch.no_grad()
def check_ple(snapshot):
    validate_headers(snapshot)
    validate_config(snapshot)
    c = hf.Qwen4MoeTextConfig(**snapshot.config["text_config"])
    if snapshot.precision == "fp8":
        c.neuron_checkpoint_format = "fp8"
    prefix = PREFIX + "1.ple."
    with torch.device("meta"):
        reference = hf.Qwen4MoeTextPLELayer(c, 1, 0)
        candidate = PLE(c, 0, 1, None)
    table = SelectedRows(snapshot, prefix + "ple_embedding.ngram_embedding.")
    for module in (reference, candidate):
        module.ple_embedding.ngram_embedding = table
        values = {k: snapshot.tensor(prefix + k) for k in module.state_dict()}
        module.load_state_dict(
            {k: v.float() if v.is_floating_point() else v for k, v in values.items()},
            strict=True,
            assign=True,
        )

    tokens = torch.tensor([17, 42, 17, c.eos_token_id, 17, 42], dtype=torch.int32)
    x = torch.randn(
        len(tokens),
        c.hidden_size * c.hc_count,
        generator=torch.Generator().manual_seed(42),
    )
    expected = x + reference(x[None], tokens[None], cache=None)[0]
    expected_ids = table.ids.pop()
    if snapshot.precision == "fp8":
        candidate.ngram_scale = table.reload_fp8()
    tail = torch.zeros(1, (c.ple_conv_kernel_size - 1) * c.ngram_size, x.shape[1])
    context = tokens.new_full((1, c.ngram_size - 1), c.eos_token_id)
    outputs = []
    for start, end in ((0, 2), (2, 5), (5, 6)):
        ids = tokens[start:end]
        out, tail = candidate(
            x[start:end], ids, tail, context, torch.tensor([len(ids)]), 0
        )
        outputs.append(out)
        context = torch.cat((context, ids[None]), 1)[:, 1 - c.ngram_size :]
    torch.testing.assert_close(torch.cat(table.ids), expected_ids, rtol=0, atol=0)
    compare(f"PLE, {len(table.values)} unique rows", torch.cat(outputs), expected)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    arguments(parser)
    args = parser.parse_args()
    check_ple(Snapshot(args.cache, args.precision, args.offline))
