"""Summarize MTP-only greedy traces without logging prompt text or token IDs."""
import argparse
from pathlib import Path


def rounds(lines):
    pending = {}
    for line in lines:
        if line.startswith("QROX_MTP_STEP "):
            _, seq, depth, confidence = line.split()
            steps = pending.setdefault(seq, [])
            if int(depth) != len(steps) + 1 or not 0 <= float(confidence) <= 1:
                raise ValueError("Invalid MTP step or missing feedback")
            steps.append(float(confidence))
        elif line.startswith("QROX_MTP_SKIP "):
            _, seq = line.split()
            if seq in pending:
                raise ValueError("Cannot skip a pending MTP round")
            # The target still evaluates one row on a draft-free step.
            yield [], 0
        elif line.startswith("QROX_MTP_ACCEPT "):
            _, seq, accepted = line.split()
            steps = pending.pop(seq, [])
            if not 0 <= int(accepted) <= len(steps):
                raise ValueError("Inconsistent MTP acceptance")
            if steps:
                yield steps, int(accepted)
    if pending:
        raise ValueError("Missing final MTP feedback")


def continuation(samples, threshold):
    # A continuation after depth d pays for one more draft and verification row.
    # Only count the first cut per round, including all later rows it removes.
    saved = lost = 0
    for steps, accepted in samples:
        for depth, confidence in enumerate(steps[:-1], 1):
            if confidence < threshold:
                saved += len(steps) - depth
                lost += max(0, accepted - depth)
                break
    return saved, lost


def width_costs(lines):
    """Read one full-stream sweep, without mixing alternative kernel runs."""
    costs = {}
    for line in lines:
        if not line.startswith("Stream B="):
            continue
        fields = dict(pair.split("=") for pair in line.split() if "=" in pair)
        width = int(fields["B"])
        cost = float(fields["packed_ms"])
        if (fields["matrices"] != "413" or fields["bytes"] != "2401189888"
                or width in costs or not 0 < cost < float("inf")):
            raise ValueError("Expected one full Q8 sweep including the output head")
        costs[width] = cost
    if 1 not in costs:
        raise ValueError("Missing single-token measurement")
    return costs


def projection_ratio(samples, costs, threshold):
    """Serial trace only. Count one target row plus the retained draft per round."""
    emitted = 0
    total = 0
    for steps, accepted in samples:
        keep = next((i for i, p in enumerate(steps, 1) if p < threshold), len(steps))
        emitted += 1 + min(accepted, keep)
        total += costs[1 + keep]
    return costs[1] * emitted / total


def q8_pass_bytes(samples, lines):
    """One Qwen4 target Q8 pass per serial round, one output projection per proposal."""
    modes = {line.split()[1] for line in lines if line.startswith("QROX_MTP_VOCAB_GRAPH ")}
    sizes = {"65536": 65536, "131072": 131072, "ja": 8192 + (110592-94208) + (248320-147456)}
    if len(modes) > 1 or not modes <= sizes.keys():
        raise ValueError("Inconsistent MTP vocab trace")
    rows = sizes[modes.pop()] if modes else 248320
    return len(samples)*2401189888, sum(len(s) for s, _ in samples)*rows*(2048//32)*34


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--widths", type=Path, help="Q8 stream sweep for single-sequence traces")
    parser.add_argument("--q8-passes", action="store_true", help="Estimate logical Qwen4 Q8 bytes for serial MTP2")
    args = parser.parse_args()
    with args.log.open() as stream:
        samples = list(rounds(stream))
    if not samples:
        parser.error("No MTP rounds found")
    if args.widths or args.q8_passes:
        with args.log.open() as stream:
            if len({line.split()[1] for line in stream if line.startswith(("QROX_MTP_STEP ", "QROX_MTP_SKIP "))}) != 1:
                parser.error("Use a single-sequence trace for projection costs")
    if args.q8_passes:
        if any(len(s) > 2 for s, _ in samples):
            parser.error("Expected at most two proposals per round")
        target, draft = q8_pass_bytes(samples, args.log.read_text().splitlines())
        print("logical_bytes target_q8", target, "draft_output", draft, "combined", target + draft)
    if args.widths:
        costs = width_costs(args.widths.read_text().splitlines())
        if not set(range(1, 2 + max(len(s) for s, _ in samples))) <= costs.keys():
            parser.error("Missing measured verification widths")
        print("width break_even_mean_accepted perfect_acceptance_ratio (Q8 only)")
        for width, cost in sorted(costs.items()):
            print(width, round(cost / costs[1] - 1, 3), round(width * costs[1] / cost, 3))
        print("threshold Q8_projection_ratio (fixed rounds, excludes drafting and experts)")
        for threshold in (0, .5, .7, .8, .9, .95, .99, 1):
            print(threshold, round(projection_ratio(samples, costs, threshold), 3))
    print("rounds", len(samples), "draft_free", sum(not s for s, _ in samples))
    for i in range(max(len(s) for s, _ in samples)):
        print("depth", i + 1, "accepted", sum(n > i for _, n in samples),
              "offered", sum(len(s) > i for s, _ in samples))
    print("threshold skipped_rows lost_accepts (fixed rounds)")
    for threshold in (.25, .5, .7, .8, .9, .95, .99):
        print(threshold, *continuation(samples, threshold))


if __name__ == "__main__":
    main()
