"""Estimate logical weight bytes for a Qwen4-35B-A3B decode step."""
import argparse
from collections import Counter
from math import prod
from pathlib import Path
import struct
import re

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
    shapes = Counter()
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
                if label == "Q8_0":
                    shapes[shape] += 1
                if shape[0] % block:
                    raise ValueError(f"Invalid block width for {name}")
                if "_exps." in name:
                    if shape[-1] != 256:
                        raise ValueError(f"Expected 256 experts in {name}")
                    shape = (*shape[:-1], 8)
                totals[label] += prod(shape) // block * size
    return totals, shapes


def summarize(shapes, lines):
    """Per-shape medians multiplied by occurrence count. Exclude logits for prefill."""
    samples = {}
    for line in lines:
        match = re.search(r"Q8 K=(\d+) rows=(\d+) B=(\d+) .*base_us=([\d.]+) packed_us=([\d.]+)", line)
        if not match:
            continue
        k, rows, batch, base, packed = match.groups()
        key = int(k), int(rows), int(batch)
        if key in samples:
            raise ValueError("Use one dense run per file, duplicate " + str(key))
        samples[key] = float(base), float(packed)
    if not samples:
        raise ValueError("No dense timings")
    for batch in (1, 6, 128):
        count, total, base, packed = 0, 0, 0., 0.
        for (k, rows), n in shapes.items():
            if batch == 128 and rows == 248320:
                continue
            total += n
            if (k, rows, batch) in samples:
                a, b = samples[k, rows, batch]
                count += n
                base += a*n
                packed += b*n
        if packed:
            print(f"Q8 B={batch} measured={count}/{total} base={base/1000:.2f} ms "
                  f"packed={packed/1000:.2f} ms ratio={base/packed:.3f}x")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shards", nargs="+", type=Path)
    parser.add_argument("--profile", type=Path, help="stdout of one build/dense run")
    args = parser.parse_args()
    totals, shapes = estimate(args.shards)
    total = sum(totals.values())
    for label, size in totals.most_common():
        print(f"{label:8} {size:14,d} B {size/total:6.2%}")
    print(f"Total    {total:14,d} B")
    tiled = sum(k * (rows//16*16) * n * 34//32 for (k, rows), n in shapes.items()
                if k in (256,512,2048,4096,8192) and (rows%16 == 0 or (k, rows)==(8192,260)))
    if totals["Q8_0"]:
        print(f"Q8 tile coverage {tiled:,} B ({tiled/totals['Q8_0']:.3%})")
    if args.profile:
        summarize(shapes, args.profile.read_text().splitlines())
