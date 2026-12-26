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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    args = parser.parse_args()
    with args.log.open() as stream:
        samples = list(rounds(stream))
    if not samples:
        parser.error("No MTP rounds found")
    print("rounds", len(samples))
    for i in range(max(len(s) for s, _ in samples)):
        print("depth", i + 1, "accepted", sum(n > i for _, n in samples),
              "offered", sum(len(s) > i for s, _ in samples))
    print("threshold skipped_rows lost_accepts (fixed rounds)")
    for threshold in (.25, .5, .7, .8, .9, .95, .99):
        print(threshold, *continuation(samples, threshold))


if __name__ == "__main__":
    main()
