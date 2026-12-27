"""Estimate active Expert counts from one full-width single-request Qwen4 trace."""
import argparse
from collections import Counter
from itertools import accumulate
import math


def counts(lines, steps):
    rows = []
    for line in lines:
        if line.startswith("QROX_MASS "):
            _, layer, *raw = line.split()
            weights = list(map(float, raw))
            if (len(weights) != 8 or not all(math.isfinite(v) and v >= 0 for v in weights)
                    or weights != sorted(weights, reverse=True) or abs(sum(weights)-1) > 1e-4):
                raise ValueError("Expected eight descending normalized weights")
            rows.append((int(layer), weights))
    start = len(rows) - steps*40
    if (steps < 1 or start < 0 or any(i != 39 for i, _ in rows[:start])
            or any(layer != i % 40 for i, (layer, _) in enumerate(rows[start:]))):
        raise ValueError("Expected complete single-token decode steps after prompt")
    result = {}
    for pct in (70, 80, 90, 95, 100):
        hist = Counter()
        for _, weights in rows[start:]:
            threshold = sum(weights)*pct/100
            k = next((j for j, mass in enumerate(accumulate(weights), 1) if mass >= threshold), 8)
            hist[8 if pct == 100 else k] += 1
        result[pct] = [hist[i] for i in range(1, 9)]
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("log", type=argparse.FileType("r"))
    p.add_argument("--steps", type=int, default=127)
    args = p.parse_args()
    print("pct mean_active kept_1_to_8")
    for pct, hist in counts(args.log, args.steps).items():
        average = sum(i*n for i,n in enumerate(hist, 1))/sum(hist)
        print(pct, f"{average:.4f}", *hist)
