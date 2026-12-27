"""Extract or inspect a 39-layer Qwen4 synthetic ledger routing fixture."""
import argparse
from collections import Counter
from pathlib import Path
import re


def extract(log):
    records = re.findall(rb"QROX_CAPTURE ([0-9a-f]{8192})\r?$", log, re.MULTILINE)
    return bytes.fromhex(b"".join(records).decode("ascii"))


def validate(data):
    if len(data) != 39*512*8:
        raise ValueError("Expected exactly 39 layers of 512 tokens")
    if any(len(set(data[i:i+8])) != 8 for i in range(0, len(data), 8)):
        raise ValueError("Duplicate expert within one token")


def counts(data, layers, tokens):
    return [hits for layer in layers
            for hits in Counter(data[4096*layer:4096*layer+8*tokens]).values()]


def ownership(layer, rows, workers):
    """Count 16-row products and distinct input vectors per worker, not cache misses."""
    slots = [[] for _ in range(256)]
    for i, expert in enumerate(layer):
        slots[expert].append(i // 8 if rows == 512 else i)
    units = rows // 16
    total = len(layer) * units
    loads = [0] * workers
    inputs = [set() for _ in loads]
    base = 0
    for group in slots:
        count = len(group)
        if not count:
            continue
        previous = 0
        for worker in range(workers):
            pos = total * (worker + 1) // workers
            cut = min(units, max(0, (pos - base + count // 2) // count))
            if cut > previous:
                inputs[worker].update(group)
                loads[worker] += count * (cut - previous)
            previous = cut
        base += count * units
    return loads, sum(map(len, inputs))


def tiled_load(layer, rows, workers, adaptive, minimum=32):
    """Estimate hot B=512 work in 16x16 microtiles, excluding cold experts."""
    strip = 128
    while adaptive and strip > 16 and 2 * rows < workers * strip:
        strip //= 2
    loads = [0] * workers
    cursor = 0
    for _, hits in sorted(Counter(layer).items()):
        if hits < minimum:
            continue
        for _ in range(rows // strip):
            loads[cursor] += (strip // 16) * ((hits + 15) // 16)
            cursor = (cursor + 1) % workers
    return strip, loads


def team_load(layer, rows, minimum=32):
    """Mirror the 32-worker packed kernel, counting only full 16x16 products."""
    strip = {512: 64, 2048: 128}[rows]
    workers = rows // strip
    loads = [0] * (32 // workers)
    costs = sorted(((hits + 15) // 16 for hits in Counter(layer).values()
                    if hits >= minimum), reverse=True)
    for cost in costs:
        loads[loads.index(min(loads))] += cost * (strip // 16)
    return strip, [load for load in loads for _ in range(workers)]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("--from-log", type=Path, help="Create a fixture from QROX_ROUTES=capture")
    parser.add_argument("--workers", type=int, choices=range(1, 33), metavar="1..32",
                        help="Model local row ownership and packed Expert strips on 39 layers")
    args = parser.parse_args()
    raw = extract(args.from_log.read_bytes()) if args.from_log else args.fixture.read_bytes()
    validate(raw)
    if args.from_log:
        with args.fixture.open("xb") as f:
            f.write(raw)
    for selected in (range(39), range(1, 39, 3)):
        for b in (128, 512):
            hits = counts(raw, selected, b)
            print(f"layers={len(selected)} B={b} max={max(hits)}",
                  *(f"at_least_{t}={sum(v for v in hits if v >= t)/sum(hits):.2%}"
                    for t in (12, 16, 32, 64)))
            if b >= 256:
                partial = [v for v in hits if 16 <= v < 32]
                lanes = sum(16*((v+15)//16) for v in partial)
                if lanes:
                    print(f"layers={len(selected)} B={b} hits=16..31 assignments={sum(partial)/sum(hits):.2%}",
                          f"active_lanes={sum(partial)}/{lanes} ({sum(partial)/lanes:.2%})")

    if args.workers:
        for b in (128, 512):
            for rows in (512, 2048):
                stats = [ownership(raw[i:i+8*b], rows, args.workers)
                         for i in range(0, len(raw), 4096)]
                peak = max(max(load)*args.workers/sum(load) for load, _ in stats)
                vectors = sum(v for _, v in stats)
                baseline = len(stats)*args.workers*b*(1 if rows == 512 else 8)
                print(f"B={b} rows={rows} peak/mean={peak:.4f}",
                      f"worker_vectors={vectors}/{baseline} ({vectors/baseline:.2%})")
        for rows in (512, 2048):
            for adaptive, minimum in ((False, 32), (True, 32), (True, 16)):
                ratios = []
                for i in range(0, len(raw), 4096):
                    strip, load = tiled_load(raw[i:i+4096], rows, args.workers, adaptive, minimum)
                    if sum(load):
                        ratios.append(max(load)*args.workers/sum(load))
                if ratios:
                    print(f"hot B=512 rows={rows} strip={strip} minimum={minimum} layers={len(ratios)}",
                          f"mean_peak_ratio={sum(ratios)/len(ratios):.3f} worst={max(ratios):.3f}")

            if args.workers == 32:
                ratios = []
                for i in range(0, len(raw), 4096):
                    strip, load = team_load(raw[i:i+4096], rows)
                    if sum(load):
                        ratios.append(max(load)*32/sum(load))
                if ratios:
                    print(f"teams B=512 rows={rows} strip={strip} minimum=32 layers={len(ratios)}",
                          f"mean_peak_ratio={sum(ratios)/len(ratios):.3f} worst={max(ratios):.3f}")
