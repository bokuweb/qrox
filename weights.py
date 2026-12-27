"""Estimate logical weight bytes for a Qwen4-35B-A3B decode step."""
import argparse
from collections import Counter
from math import prod
from pathlib import Path
import struct
import re

# GGML type -> label, elements per block, bytes per block
FORMATS = {0: ("F32", 1, 4), 1: ("F16", 1, 2), 2: ("Q4_0", 32, 18), 6: ("Q5_0", 32, 22), 8: ("Q8_0", 32, 34),
           12: ("Q4_K", 256, 144), 13: ("Q5_K", 256, 176),
           14: ("Q6_K", 256, 210), 23: ("IQ4_XS", 256, 136), 30: ("BF16", 1, 2)}


def tensor_index(f, *, layout=False):
    """Return aligned data start and descriptors including relative offsets."""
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
    alignment = 32
    for _ in range(metadata):
        key = f.read(read("<Q"))
        kind = read("<I")
        if key == b"general.alignment":
            if kind != 4:
                raise ValueError("Expected uint32 alignment")
            alignment = read("<I")
            if not alignment or alignment % 8:
                raise ValueError("Invalid GGUF alignment")
        else:
            skip(kind)
    entries = []
    descriptors = []
    for _ in range(count):
        name = f.read(read("<Q")).decode()
        shape = tuple(read("<Q") for _ in range(read("<I")))
        if layout:
            descriptors.append(f.tell())
        kind = read("<I")
        entries.append((name, shape, kind, read("<Q")))
    base = (f.tell() + alignment - 1) // alignment * alignment
    return (base, entries, descriptors, alignment) if layout else (base, entries)


def tensors(f):
    for name, shape, kind, _ in tensor_index(f)[1]:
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


def timings(lines):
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
    return samples


def comparison_summary(shapes, lines, label):
    """Average the two per-shape medians per setting in an ABBA comparison."""
    flags, runs = [], []
    for line in lines:
        if line.startswith(label+"="):
            flags.append(line.strip())
            runs.append([])
        elif runs:
            runs[-1].append(line)
    decode = label != "Panel"
    candidate = "small" if label == "Dual" and "Dual=small" in flags else "1"
    if flags != [f"{label}={n}" for n in (0,candidate,candidate,0)]:
        raise ValueError(f"Expected {label} runs 0,{candidate},{candidate},0")
    if decode and any(line.startswith("Stream B=1 ") for run in runs for line in run):
        samples = []
        for run in runs:
            rows = [line for line in run if line.startswith("Stream B=1 ")]
            if len(rows) != 1:
                raise ValueError("Expected one stream measurement per run")
            fields = dict(part.split("=") for part in rows[0].split()[1:] if "=" in part)
            if (fields["matrices"],fields["bytes"]) != ("413","2401189888"):
                raise ValueError("Expected full Qwen4 Q8 stream")
            samples.append((float(fields["base_ms"]),float(fields["packed_ms"])))
        base = sum(s[0] for s in samples)/4
        off = (samples[0][1]+samples[3][1])/2
        on = (samples[1][1]+samples[2][1])/2
        if min(base,off,on) <= 0:
            raise ValueError("Nonpositive stream timing")
        print(f"Stream {label}={candidate} base={base:.3f} ms off={off:.3f} ms on={on:.3f} ms "
              f"off/on={off/on:.3f}x base/on={base/on:.3f}x")
    data = [timings(run) for run in runs]
    for batch in ((1,) if decode else (17, 128)):
        off = on = base = 0.
        for (k, rows), n in shapes.items():
            if rows == 248320 and batch != 1:
                continue
            key = k, rows, batch
            if any(key not in run for run in data):
                raise ValueError(f"Missing Q8 {label} measurement for {key}")
            base += sum(run[key][0] for run in data)*n/4
            off += (data[0][key][1]+data[3][key][1])*n/2
            on += (data[1][key][1]+data[2][key][1])*n/2
        if min(base, off, on) <= 0:
            raise ValueError("Nonpositive comparison timing")
        print(f"Q8 B={batch} base={base/1000:.2f} ms off={off/1000:.2f} ms on={on/1000:.2f} ms "
              f"off/on={off/on:.3f}x base/off={base/off:.3f}x base/on={base/on:.3f}x")


def summarize(shapes, lines):
    """Per-shape medians multiplied by occurrence count. Exclude logits for prefill."""
    for label in ("Panel", "Dual", "QROX_Q8_FOUR"):
        if any(line.startswith(label+"=") for line in lines):
            return comparison_summary(shapes, lines, label)
    samples = timings(lines)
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
    parser.add_argument("--profile", type=Path, help="stdout of one build/dense run or a Q8 panel or decode comparison")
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
