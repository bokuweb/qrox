"""Logical weight reuse in small batches after the six requests launch."""
import argparse
from collections import defaultdict
from pathlib import Path

from decode_routes import sizes


def analyze(lines, dense, expert, omitted=None):
    if len(expert) != 40:
        raise ValueError("Expected 40 layers")
    launches = 0
    counts = defaultdict(list)
    batch = []
    for line in lines:
        if "launch_slot_:" in line and "processing task" in line:
            launches += 1
        if launches < 6 or not line.startswith("QROX_VERIFY_ROUTE "):
            continue
        layer, rows, active = map(int, line.split()[1:])
        # Prompt chunks wider than eight log only their final output layer.
        if (omitted is not None and layer == 39 and 8 <= active <= rows*8
                and 1 <= rows <= 6 and (not batch or (len(batch) == 39 and rows < width))):
            omitted.append((width if batch else 0, rows))
            batch = []
            continue
        if layer != len(batch) or not 1 <= rows <= 6 or not 8 <= active <= rows*8:
            raise ValueError("Invalid small batch record")
        if batch and rows != width:
            raise ValueError("Batch width changed within step")
        width = rows
        batch.append(active)
        if len(batch) == 40:
            counts[width].append(batch)
            batch = []
    if batch or not counts or launches != 6:
        raise ValueError("Expected six launches and complete steps")
    for width, steps in sorted(counts.items()):
        active = [sum(layer) for layer in zip(*steps)]
        used = sum(n*s for n, s in zip(active, expert))
        rows = width*len(steps)
        yield (width, len(steps), sum(active)/(40*len(steps)),
               1-used/(8*rows*sum(expert)), (dense*len(steps)+used)/rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("shards", type=Path, nargs="+")
    args = parser.parse_args()
    print("width steps mean_unique_experts expert_saving ideal_bytes_per_token")
    omitted = []
    with args.log.open() as log:
        for w, n, unique, saving, traffic in analyze(log, *sizes(args.shards), omitted):
            print(w, n, f"{unique:.2f} {saving:.2%} {traffic:.0f}")
    print("excluded (initial width or 0 if absent, final width)", omitted)
