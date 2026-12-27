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


def survey_widths(ranks, k):
    """Include one target token and stop at the first non-greedy choice."""
    if not 1 <= k <= 4 or not ranks:
        raise ValueError("Expected candidate ranks and top k in 1..4")
    widths = []
    for i, row in enumerate(ranks):
        if not 1 <= len(row) <= len(ranks)-i or any(r not in range(5) for r in row):
            raise ValueError("Invalid survey ranks")
        width = 1
        for rank in row:
            width += 1 <= rank <= k
            if rank != 1:
                break
        widths.append(width)
    return widths + [1]


def oracle_costs(trace, width, dense, expert, draft_bytes=0, limits=None):
    """Minimum logical bytes by round count, with perfect foresight and no rejects."""
    if not trace or width < 1 or draft_bytes < 0 or any(len(row) != len(expert) for row in trace):
        raise ValueError("Expected nonempty trace, matching layer sizes and positive width")
    if limits is None:
        limits = [width] * len(trace)
    if len(limits) != len(trace) or min(limits) < 1:
        raise ValueError("Expected a positive width for every step")
    # dp[end][rounds] includes all accepted tokens before end. Extend each
    # partition by one pass and incrementally union the chosen expert IDs.
    dp = [{} for _ in range(len(trace) + 1)]
    dp[0][0] = 0
    for start, row in enumerate(trace):
        seen = [set() for _ in row]
        cost = dense
        for pos in range(start, min(len(trace), start + min(width, limits[start]))):
            if pos > start:
                cost += draft_bytes
            for ids, used, size in zip(trace[pos], seen, expert):
                cost += len(ids - used) * size
                used.update(ids)
            target = dp[pos + 1]
            for rounds, previous in dp[start].items():
                total = previous + cost
                if rounds + 1 not in target or total < target[rounds + 1]:
                    target[rounds + 1] = total
    return dp[-1]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("shards", type=Path, nargs="+")
    parser.add_argument("--from-log", type=Path)
    parser.add_argument("--oracle", action="store_true", help="Ideal verification partitions for 4x less traffic")
    parser.add_argument("--ranks", type=Path, help="JSON array of rank lists for the same completion")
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

    if args.oracle:
        from mtp_profile import head_bytes
        for mode in ("free", "ctx16"):
            draft = 0 if mode == "free" else head_bytes(None, mode)
            for width in (4, 5, 6, 8, 12, 16):
                costs = oracle_costs(trace, width, dense, expert, draft)
                baseline = costs[len(trace)]
                feasible = [n for n, cost in costs.items() if 4*cost <= baseline]
                accepted = len(trace)-max(feasible) if feasible else None
                print(f"oracle={mode} width={width} draft_bytes={draft} "
                      f"best_ratio={baseline/min(costs.values()):.3f} min_accepted={accepted}")

    if args.ranks:
        import json
        ranks = json.loads(args.ranks.read_text())
        for k in range(1, 5):
            limits = survey_widths(ranks, k)
            costs = oracle_costs(trace, max(limits), dense, expert, limits=limits)
            print(f"top={k} min_calls={min(costs)} free_draft_ratio={costs[len(trace)]/min(costs.values()):.3f}")
