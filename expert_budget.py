"""Estimate per-layer expert budgets from an unpruned single-generation trace."""
import argparse
import math
import statistics


def profile(lines, steps):
    if steps < 1:
        raise ValueError("Expected positive decode length")
    tail, change, timing = [], [], []
    for line in lines:
        if line.startswith("QROX_TAIL "):
            _, layer, *values = line.split()
            tail.append((int(layer), list(map(float, values))))
        elif line.startswith("QROX_FFN_CHANGE "):
            _, layer, width, delta, energy = line.split()
            if width == "1":
                change.append((int(layer), float(delta), float(energy)))
        elif line.startswith("QROX_LAYER_US "):
            _, name, us = line.split()
            _, layer, kind, _ = name.split(".")
            timing.append((int(layer), kind, int(us)))
    # The prompt can project just its last row at layer 39.
    count = steps * 40
    if len(change) != count or len(tail) < count or len(timing) < count*3:
        raise ValueError("Expected a complete single decode with unfused Expert timings")
    tail, timing = tail[-count:], timing[-3*count:]
    costs, errors = [[] for _ in range(40)], [[0.0]*7 for _ in range(40)]
    for i, (layer, delta, energy) in enumerate(change):
        row, values = tail[i]
        ops = timing[i*3:i*3+3]
        if (layer != i % 40 or row != layer or len(values) != 7 or
                sorted((l, k) for l, k, _ in ops) != [(layer, "ffn_"+k+"_exps") for k in ("down", "gate", "up")]):
            raise ValueError("Misaligned Expert trace")
        if min(energy, values[0]) <= 0 or not all(math.isfinite(x) and x >= 0 for x in [delta, energy, *values]):
            raise ValueError("Invalid Expert energy")
        costs[layer].append(sum(us for _, _, us in ops))
        # Proxy for relative residual error. HC mixing can change its direction and magnitude.
        for j, error in enumerate(values[1:]):
            errors[layer][j] += error / values[0] * delta / energy / steps
    return [statistics.median(c) for c in costs], errors


def plan(errors, slots):
    if not 2*len(errors) <= slots <= 8*len(errors):
        raise ValueError("Budget must allow 2 to 8 experts per layer")
    best = {0: (0., "")}
    for row in errors:
        new = {}
        for used, (cost, prefix) in best.items():
            for k, err in enumerate(row, 2):
                candidate = cost + err, prefix + str(k)
                if used+k <= slots and (used+k not in new or candidate < new[used+k]):
                    new[used+k] = candidate
        best = new
    return best[slots][1]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=argparse.FileType("r"))
    parser.add_argument("--steps", type=int, default=127)
    parser.add_argument("--slots", type=int, default=280)
    args = parser.parse_args()
    costs, errors = profile(args.log, args.steps)
    result = plan(errors, args.slots)
    print("layer median_us rms2 rms3 rms4 rms5 rms6 rms7 k")
    for i, row in enumerate(errors):
        print(i, costs[i], *(f"{math.sqrt(x):.6g}" for x in row[:-1]), result[i])
    print("plan", result)
