"""Count logical weight reads for a single greedy Qwen4 MTP decode."""
import argparse
import json
from pathlib import Path

from decode_routes import sizes
from mtp_profile import account_for_tail, q8_pass_bytes, rounds


def expert_traffic(lines, samples, sizes_by_layer):
    # Exclude the prompt (its last chunk may also have <= 8 rows).
    started = False
    records = []
    for line in lines:
        if line.startswith(("QROX_MTP_STEP ", "QROX_MTP_DROP ", "QROX_MTP_SKIP ")):
            if line.split()[1] != "0":
                raise ValueError("Expected a single request in slot 0")
            started = True
        if started and line.startswith("QROX_VERIFY_ROUTE "):
            records.append(tuple(map(int, line.split()[1:])))
    if len(records) != len(samples) * 40 or len(sizes_by_layer) != 40:
        raise ValueError("Expected all 40 target layers for each verification")
    unique = unshared = 0
    for i, (steps, _) in enumerate(samples):
        width = 1 + len(steps)
        for layer, size in enumerate(sizes_by_layer):
            index, rows, active = records[i * 40 + layer]
            if index != layer or rows != width or not 8 <= active <= 8 * rows:
                raise ValueError(f"Inconsistent route at round {i}, layer {layer}")
            unique += active * size
            unshared += 8 * rows * size
    return unique, unshared


def summarize(lines, generated, shards):
    samples = account_for_tail(list(rounds(lines)), generated)
    dense, expert = sizes(shards)
    used, upper = expert_traffic(lines, samples, expert)
    _, draft = q8_pass_bytes(samples, lines)
    return dict(rounds=len(samples), rows=sum(len(s)+1 for s, _ in samples),
                baseline_bytes=(generated - 1) * (dense + 8 * sum(expert)),
                dense_bytes=dense * len(samples), expert_unique_bytes=used,
                expert_unshared_bytes=upper, draft_head_bytes=draft,
                combined_bytes=dense * len(samples) + used + draft)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("shards", type=Path, nargs="+")
    parser.add_argument("--generated", required=True, type=int)
    args = parser.parse_args()
    print(json.dumps(summarize(args.log.read_text().splitlines(), args.generated, args.shards)))
