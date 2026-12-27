"""Compare two serial workload.py MTP runs with identical proposal histories."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

from mtp_profile import account_for_tail, cache_stats, rounds, stage_times


def replay_trace(lines, generated, kv):
    samples = account_for_tail(list(rounds(lines)), generated)
    events = [s for s in lines if s.startswith(("QROX_MTP_STEP ", "QROX_MTP_SUFFIX ", "QROX_MTP_DROP ",
              "QROX_MTP_ACCEPT ", "QROX_MTP_SKIP ", "QROX_MTP_KEPT "))]
    graph = [s.split()[-1] for s in lines if s.startswith("QROX_MTP_CACHE_GRAPH ")]
    writes = [s.split()[-1] for s in lines if s.startswith("QROX_MTP_KV_GRAPH ")]
    if not graph or writes != (graph if kv else []):
        raise ValueError("Unexpected or missing replay graph")
    stages = stage_times(lines)
    start = next(i for i, s in enumerate(lines) if s.startswith("QROX_MTP_US draft "))
    timings = [tuple(map(int, s.split()[2:])) for s in lines[start:]
               if s.startswith("QROX_MTP_US cache ")]
    if not timings:
        raise ValueError("Missing post-prompt replay")
    widths, times = zip(*timings)
    history = json.dumps([events, widths]).encode()
    return dict(history_sha256=sha256(history).hexdigest(), kv=kv,
                target_width_counts=dict(sorted(Counter(1+len(s) for s,_ in samples).items())),
                stage_us=stages, cache=cache_stats(lines), median_cache_us=median(times))


def compare(before, after):
    result = []
    for path, kv in ((before, False), (after, True)):
        row = json.loads((path/"results.jsonl").read_text())
        if row["parallel"] != 1 or row["mode"] != "mtp4":
            raise ValueError("Expected one serial mtp4 run")
        # Early logs only marked the reference mode. Check actual graph markers below.
        if "mtp_kv_only" in row and (not row["mtp_cache_only"] or row["mtp_kv_only"] != kv):
            raise ValueError("Unexpected cache policy")
        lines = (path/"mtp4-0-1.log").read_text().splitlines()
        summary = replay_trace(lines, row["output_tokens"], kv)
        summary.update({key:row[key] for key in ("mtp_min", "mtp_prefix", "mtp_vocab_mode",
                        "input_tokens", "output_tokens", "accepted_tokens", "draft_tokens",
                        "single_tps", "critical_prompt_ms", "critical_decode_ms")})
        summary["token_hash"] = row["timings"][0]["token_hash"]
        result.append(summary)
    for field in ("token_hash", "history_sha256", "input_tokens", "output_tokens",
                  "mtp_min", "mtp_prefix", "mtp_vocab_mode", "accepted_tokens", "draft_tokens"):
        if result[0][field] != result[1][field]:
            raise ValueError("Replay mismatch in " + field)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    args = parser.parse_args()
    for row in compare(args.before, args.after):
        print(json.dumps(row))
