"""Estimate logical weight reuse if consecutive decode steps could be grouped."""
import argparse
from collections import Counter
from math import prod
from pathlib import Path
import re

from weights import FORMATS, estimate, tensors


def extract(log):
    records = re.findall(rb"QROX_STEP ([0-9a-f]{16})\r?$", log, re.MULTILINE)
    # This specific 128-token completion includes a final prompt projection
    # and one full step preceding the 127 timed evaluations.
    if len(records) != 1 + 128*40:
        raise ValueError(f"Unexpected record count {len(records)}")
    return bytes.fromhex(b"".join(records[-127*40:]).decode())


def steps(raw):
    if not raw or len(raw) % 320:
        raise ValueError("Expected complete 40-layer steps")
    groups = [set(raw[i:i+8]) for i in range(0, len(raw), 8)]
    if any(len(group) != 8 for group in groups):
        raise ValueError("Duplicate expert within one token")
    return [groups[i:i+40] for i in range(0, len(groups), 40)]


def sizes(paths):
    total = sum(estimate(paths)[0].values())
    counts, sizes = Counter(), Counter()
    for path in paths:
        with path.open("rb") as f:
            for name, shape, kind in tensors(f):
                if "_exps." in name and not name.startswith("blk.40."):
                    layer = int(name.split(".")[1])
                    _, block, size = FORMATS[kind]
                    sizes[layer] += prod(shape[:-1])//block*size
                    counts[layer] += 1
    if counts != Counter({i: 3 for i in range(40)}):
        raise ValueError("Expected three expert tensors per layer")
    return total - 8*sum(sizes.values()), [sizes[i] for i in range(40)]


def traffic(trace, width, dense, expert):
    # Average over all complete sliding windows to avoid alignment bias.
    windows = len(trace)-width+1
    if windows < 1:
        raise ValueError("Trace shorter than window")
    unique = sum(len(set.union(*layer))*size
                 for i in range(windows)
                 for layer, size in zip(zip(*trace[i:i+width]), expert))
    return dense/width + unique/(windows*width)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("shards", type=Path, nargs="+")
    parser.add_argument("--from-log", type=Path)
    args = parser.parse_args()
    raw = extract(args.from_log.read_bytes()) if args.from_log else args.fixture.read_bytes()
    trace = steps(raw)
    dense, expert = sizes(args.shards)
    if args.from_log:
        with args.fixture.open("xb") as f:
            f.write(raw)
    base = traffic(trace, 1, dense, expert)
    print(f"steps={len(trace)} shared={dense} experts={base-dense:.0f}")
    for width in (1, 2, 4, 6, 8):
        cost = traffic(trace, width, dense, expert)
        print(f"width={width} bytes/token={cost:.0f} ratio={base/cost:.3f} "
              f"expert_saving={1-(cost-dense/width)/(base-dense):.2%}")
