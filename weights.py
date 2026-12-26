"""Estimate logical weight bytes for a Qwen4-35B-A3B decode step."""
import argparse
from collections import Counter
from math import prod
from pathlib import Path
import struct

# GGML type -> label, elements per block, bytes per block
FORMATS = {0: ("F32", 1, 4), 1: ("F16", 1, 2), 8: ("Q8_0", 32, 34),
           12: ("Q4_K", 256, 144), 13: ("Q5_K", 256, 176),
           14: ("Q6_K", 256, 210), 23: ("IQ4_XS", 256, 136), 30: ("BF16", 1, 2)}


def tensors(f):
    def read(fmt):
        return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]

    def skip(kind):
        if kind == 8:
            f.seek(read("<Q"), 1)
        elif kind == 9:
            item, count = read("<I"), read("<Q")
            for _ in range(count):
                skip(item)
        else:
            f.seek((1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8)[kind], 1)

    if f.read(4) != b"GGUF" or read("<I") != 3:
        raise ValueError("Expected little-endian GGUF v3")
    count, metadata = read("<Q"), read("<Q")
    for _ in range(metadata):
        skip(8)
        skip(read("<I"))
    for _ in range(count):
        name = f.read(read("<Q")).decode()
        shape = tuple(read("<Q") for _ in range(read("<I")))
        kind = read("<I")
        read("<Q")  # offset
        yield name, shape, kind


def estimate(paths):
    totals, seen = Counter(), set()
    for path in paths:
        with path.open("rb") as f:
            for name, shape, kind in tensors(f):
                if name in seen:
                    raise ValueError(f"Duplicate tensor {name}")
                seen.add(name)
                if name.startswith("blk.40.") or name in ("token_embd.weight", "per_layer_token_embd.weight"):
                    continue
                label, block, size = FORMATS[kind]
                if shape[0] % block:
                    raise ValueError(f"Invalid block width for {name}")
                if "_exps." in name:
                    if shape[-1] != 256:
                        raise ValueError(f"Expected 256 experts in {name}")
                    shape = (*shape[:-1], 8)
                totals[label] += prod(shape) // block * size
    return totals


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shards", nargs="+", type=Path)
    totals = estimate(parser.parse_args().shards)
    total = sum(totals.values())
    for label, size in totals.most_common():
        print(f"{label:8} {size:14,d} B {size/total:6.2%}")
    print(f"Total    {total:14,d} B")
