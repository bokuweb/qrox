"""Measure real Q8_0 decode weight compression without modifying the model."""
import argparse
from math import prod
from pathlib import Path
import subprocess

from weights import estimate, tensor_index


def ranges(path):
    with path.open('rb') as f:
        base, entries = tensor_index(f)
    size = path.stat().st_size
    for name, shape, kind, offset in entries:
        if kind != 8 or name.startswith("blk.40.") or name in ("token_embd.weight", "per_layer_token_embd.weight"):
            continue
        if len(shape) != 2 or shape[0] % 32:
            raise ValueError(f"Invalid Q8_0 matrix {name}")
        blocks = prod(shape) // 32
        if base + offset + blocks * 34 > size:
            raise ValueError(f"Truncated Q8_0 matrix {name}")
        yield base + offset, blocks


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs="+")
    parser.add_argument("--tool", default="build/q8-storage")
    args = parser.parse_args()
    expected = estimate(args.paths)[0]["Q8_0"]
    measured = 0
    for path in args.paths:
        spans = list(ranges(path))
        if spans:
            measured += sum(n * 34 for _, n in spans)
            subprocess.run([args.tool, path], check=True, text=True,
                           input="".join(f"{offset} {n}\n" for offset, n in spans))
    if not measured or measured != expected:
        raise SystemExit(f"Q8_0 coverage {measured}/{expected}")
