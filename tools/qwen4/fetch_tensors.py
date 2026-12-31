# SPDX-License-Identifier: Apache-2.0
"""Bounded range reads for pinned public Qwen4 checkpoints. Cache only requested bytes."""

import argparse
import json
import math
import re
import urllib.request
from pathlib import Path
from tempfile import NamedTemporaryFile

REVISIONS = {
    "bf16": ("Qwen4-35B-A3B", "c93e56b88723044caa5fb44d752795e41f7a0cc8"),
    "fp8": ("Qwen4-35B-A3B-FP8", "96ea0a8503cae69ab63ba4710bce595e50d2998e"),
}
INDEX = "model.safetensors.index.json"
MAX_JSON = 16 << 20


def unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key {key}")
        result[key] = value
    return result


def download(url, start=None, size=None):
    request = urllib.request.Request(url, headers={"Accept-Encoding": "identity"})
    if start is not None:
        end = start + size - 1
        request.add_header("Range", f"bytes={start}-{end}")
    with urllib.request.urlopen(request, timeout=60) as response:
        if start is not None:
            match = re.fullmatch(
                rf"bytes {start}-{end}/(\d+)", response.headers.get("Content-Range", "")
            )
            if response.status != 206 or not match or int(match[1]) <= end:
                raise ValueError(f"{url}: server did not honor the requested range")
            total = int(match[1])
        data = response.read((size or MAX_JSON) + 1)
        if (size is None and len(data) > MAX_JSON) or (
            size is not None and len(data) != size
        ):
            raise ValueError(f"{url}: unexpected response size {len(data)}")
        return (total if start is not None else len(data)), data


class Snapshot:
    def __init__(self, root, precision="bf16", offline=False):
        repo, revision = REVISIONS[precision]
        self.url = f"https://huggingface.co/Qwen/{repo}/resolve/{revision}"
        self.path = root / revision
        self.path.mkdir(parents=True, exist_ok=True)
        self.offline = offline
        self.precision = precision
        self.sizes = {}
        self.config = json.loads(self.read("config.json"), object_pairs_hook=unique)
        self.index = json.loads(self.read(INDEX), object_pairs_hook=unique)
        self.files = self.index["weight_map"]
        self.tensors = {}
        self.starts = {}
        files = sorted(set(self.files.values()))
        if not files or files != [
            f"model-{i:05d}-of-{len(files):05d}.safetensors"
            for i in range(1, len(files) + 1)
        ]:
            raise ValueError("incomplete or invalid shard list")
        for file in files:
            length = int.from_bytes(self.read(file, 0, 8), "little")
            if not 0 < length <= MAX_JSON or length % 8:
                raise ValueError(f"{file}: invalid header size {length}")
            self.starts[file] = 8 + length
            header = json.loads(self.read(file, 8, length), object_pairs_hook=unique)
            header.pop("__metadata__", None)
            for key, entry in header.items():
                if key in self.tensors or self.files.get(key) != file:
                    raise ValueError(f"{file}: duplicate or misindexed tensor {key}")
                self.tensors[key] = entry
        missing = self.files.keys() - self.tensors.keys()
        if missing:
            raise ValueError(f"missing indexed tensor {min(missing)}")

    def read(self, file, start=None, size=None):
        if start is not None and (start < 0 or not 0 < size <= 64 << 20):
            raise ValueError(f"{file}: invalid range or over 64 MiB")
        # Prefix each cached range with the complete remote file length.
        path = self.path / (file if start is None else f"{file}.{start}.{size}")
        if not path.exists():
            if self.offline:
                raise FileNotFoundError(path)
            total, data = download(f"{self.url}/{file}", start, size)
            with NamedTemporaryFile(dir=self.path, delete=False) as tmp:
                if start is not None:
                    tmp.write(total.to_bytes(8, "little"))
                tmp.write(data)
            Path(tmp.name).replace(path)
        else:
            data = path.read_bytes()
            if start is None:
                return data
            total, data = int.from_bytes(data[:8], "little"), data[8:]
        if start is not None and (
            len(data) != size
            or total != self.sizes.setdefault(file, total)
            or start + size > total
        ):
            raise ValueError(f"{path}: inconsistent range")
        return data

    def tensor(self, key, row=None):
        import torch

        entry = self.tensors[key]
        file = self.files[key]
        dtype = {
            "BF16": torch.bfloat16,
            "F32": torch.float32,
            "F8_E4M3": torch.float8_e4m3fn,
            "I64": torch.int64,
        }[entry["dtype"]]
        shape = entry["shape"]
        lo, hi = entry["data_offsets"]
        size = math.prod(shape) * dtype.itemsize
        if hi - lo != size:
            raise ValueError(f"{key}: inconsistent byte size")
        if row is not None:
            if not 0 <= row < shape[0]:
                raise IndexError(row)
            size //= shape[0]
            lo += row * size
            shape = shape[1:]
        data = self.read(file, self.starts[file] + lo, size)
        return torch.frombuffer(bytearray(data), dtype=dtype).reshape(shape)


def arguments(parser):
    parser.add_argument("--cache", type=Path, default=Path("build/qwen4-checkpoints"))
    parser.add_argument("--precision", choices=REVISIONS, default="bf16")
    parser.add_argument("--offline", action="store_true")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    arguments(parser)
    parser.add_argument(
        "names", nargs="*", help="optional full tensor names, up to 64 MiB each"
    )
    args = parser.parse_args()
    snapshot = Snapshot(args.cache, args.precision, args.offline)
    print(snapshot.path, len(snapshot.tensors), "tensors indexed")
    for key in args.names:
        print(key, snapshot.tensor(key).shape)
