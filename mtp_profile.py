"""Summarize MTP-only greedy traces without logging prompt text or token IDs."""
import argparse
from collections import Counter
from pathlib import Path


def rounds(lines):
    pending = {}
    awaiting_feedback = set()
    for line in lines:
        if line.startswith("QROX_MTP_STEP "):
            _, seq, depth, confidence = line.split()
            if seq in awaiting_feedback:
                raise ValueError("MTP step after drop")
            steps = pending.setdefault(seq, [])
            if int(depth) != len(steps) + 1 or not 0 <= float(confidence) <= 1:
                raise ValueError("Invalid MTP step or missing feedback")
            steps.append(float(confidence))
        elif line.startswith("QROX_MTP_SUFFIX "):
            _, depth, count = line.split()
            steps = pending.get("0", [])
            if not steps or "0" in awaiting_feedback or len(steps) != int(depth) or not 1 <= int(count) <= 14:
                raise ValueError("Invalid suffix extension")
            steps.extend([None] * int(count))
            awaiting_feedback.add("0")
        elif line.startswith("QROX_MTP_DROP "):
            _, seq, depth, confidence = line.split()
            if seq in awaiting_feedback or int(depth) != len(pending.get(seq, [])) + 1 or not 0 <= float(confidence) <= 1:
                raise ValueError("Invalid MTP drop")
            # A first-token drop means no speculative feedback will be issued.
            if seq not in pending:
                yield [], 0
            else:
                awaiting_feedback.add(seq)
        elif line.startswith("QROX_MTP_SKIP "):
            _, seq = line.split()
            if seq in pending:
                raise ValueError("Cannot skip a pending MTP round")
            # The target still evaluates one row on a draft-free step.
            yield [], 0
        elif line.startswith("QROX_MTP_ACCEPT "):
            _, seq, accepted = line.split()
            awaiting_feedback.discard(seq)
            steps = pending.pop(seq, [])
            if not 0 <= int(accepted) <= len(steps):
                raise ValueError("Inconsistent MTP acceptance")
            if steps:
                yield steps, int(accepted)
    if pending:
        raise ValueError("Missing final MTP feedback")


def account_for_tail(samples, generated):
    # Prompt evaluation emits the first token. With one token left the
    # server bypasses draft() entirely, so no STEP/SKIP event is possible.
    missing = generated - 1 - sum(1 + accepted for _, accepted in samples)
    if missing not in (0, 1):
        raise ValueError("Trace does not match the fixed output length")
    return samples + [([], 0)] * missing


def continuation(samples, threshold, *, cumulative=False):
    # A continuation after depth d pays for one more draft and verification row.
    # Only count the first cut per round, including all later rows it removes.
    saved = lost = 0
    for steps, accepted in samples:
        score = 1.0
        for depth, confidence in enumerate(steps[:-1], 1):
            if confidence is None:
                break
            score = score * confidence if cumulative else confidence
            if score < threshold:
                saved += len(steps) - depth
                lost += max(0, accepted - depth)
                break
    return saved, lost


def deep_cut(samples, threshold):
    """Count verification rows removed from existing rounds, including a failed third proposal."""
    saved = lost = 0
    for steps, accepted in samples:
        for index in range(2, len(steps)):
            if steps[index] is not None and steps[index] < threshold:
                saved += len(steps) - index
                lost += max(0, accepted - index)
                break
    return saved, lost


def confidence_bins(samples):
    """Condition on the preceding tokens matching, since verification stops on a miss."""
    bins = [[0, 0, 0] for _ in range(10)]
    for steps, accepted in samples:
        for i, confidence in enumerate(steps):
            # After the first rejection, a draft cannot possibly be accepted.
            if confidence is None:
                continue
            bucket = min(9, int(confidence * 10))
            bins[bucket][0 if i < accepted else 1 if i == accepted else 2] += 1
    return bins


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


def native_projection_ms(samples, lines):
    """Weight one decode workflow by a serial trace. Exclude the prompt token."""
    base, solo, packed, verify = [], [], [], {}
    for line in lines:
        if not line.startswith(("NativeRows ", "VerifyRows ", "Stream ")):
            continue
        fields = dict(pair.split("=") for pair in line.split() if "=" in pair)
        if fields["matrices"] == "6":
            continue  # thread-tail smoke test
        if fields["matrices"] != "413" or fields["bytes"] != "2401189888":
            raise ValueError("Expected the full Q8 sweep")
        width = int(fields["B"])
        def ms(key):
            value = float(fields[key])
            if not 0 < value < float("inf"):
                raise ValueError("Invalid Q8 duration")
            return value
        if line.startswith("Stream "):
            if width != 1:
                raise ValueError("Expected packed single-token decode")
            packed.append(ms("packed_ms"))
        elif float(fields["max_abs"]) != 0:
            raise ValueError("Native Q8 output changed")
        elif line.startswith("NativeRows ") and width == 1:
            base.append(ms("base_ms"))
            solo.append(ms("rows_ms"))
        elif line.startswith("VerifyRows ") and 2 <= width <= 5 and width not in verify:
            verify[width] = ms("rows_ms")
        else:
            raise ValueError("Unexpected or duplicate Q8 width")
    if len(base) != 2 or len(packed) != 1 or set(verify) != {2, 3, 4, 5}:
        raise ValueError("Expected one decode workflow with two native controls")
    verify[1] = sum(solo)/2
    emitted = sum(1 + accepted for _, accepted in samples)
    counts = Counter(1 + len(steps) for steps, _ in samples)
    if not counts or not counts.keys() <= verify.keys():
        raise ValueError("No matching native Q8 verification measurement")
    return dict(base=emitted*sum(base)/2, native=emitted*verify[1], packed=emitted*packed[0],
                native_mtp=sum(n*verify[w] for w, n in counts.items()))


def projection_ratio(samples, costs, threshold):
    """Serial trace only. Count one target row plus the retained draft per round."""
    emitted = 0
    total = 0
    for steps, accepted in samples:
        keep = next((i for i, p in enumerate(steps, 1) if p is not None and p < threshold), len(steps))
        emitted += 1 + min(accepted, keep)
        total += costs[1 + keep]
    return costs[1] * emitted / total


INDEXED_ROWS = {"ctx8": 8192, "ctx16": 16384, "ctxja": 16384, "ctxcode": 16384, "ja8": 8192, "ja16": 16384, "ja32": 32768}
VOCAB_ROWS = {None: 248320, **INDEXED_ROWS, "65536": 65536, "131072": 131072,
              "ja": 8192 + (110592-94208) + (248320-147456)}
HEAD_BLOCK_BYTES = {None: 34, "q8_0": 34, "q4_0": 18, "q5_0": 22}


def head_bytes(head, vocab):
    return VOCAB_ROWS[vocab] * (2048 // 32) * HEAD_BLOCK_BYTES[head]


def expert_slots(samples, lines):
    """Logical routed expert selections, including rejected target rows."""
    plans = {}
    for line in lines:
        if line.startswith("QROX_VERIFY_GRAPH "):
            _, width, plan = line.split()
            if int(width) not in range(2, 6) or len(plan) != 40 or not set(plan) <= set("2345678"):
                raise ValueError("Invalid verification graph")
            if plans and plan not in plans.values():
                raise ValueError("Mixed verification budgets")
            plans[int(width)] = plan
    widths = Counter(1 + len(steps) for steps, _ in samples)
    if plans and widths.keys() - plans.keys() - {1}:
        raise ValueError("Missing verification graph for submitted width")
    total = sum(w * n for w, n in widths.items())
    budget = sum(map(int, next(iter(plans.values())))) if plans else 320
    return dict(rows=total, single_rows=widths[1], full=total * 320,
                selected=widths[1] * 320 + (total - widths[1]) * budget)


def q8_pass_bytes(samples, lines):
    """One Qwen4 target Q8 pass per serial round, one output projection per proposal."""
    modes, heads = set(), set()
    dropped = 0
    for line in lines:
        if line.startswith("QROX_MTP_DROP "):
            dropped += 1
        if line.startswith("QROX_MTP_VOCAB_GRAPH "):
            modes.add(line.split()[1])
        if line.startswith("QROX_MTP_HEAD_GRAPH "):
            heads.add(line.split()[1])
    if len(heads) > 1 or not heads <= HEAD_BLOCK_BYTES.keys():
        raise ValueError("Inconsistent MTP head trace")
    if len(modes) > 1 or not modes <= VOCAB_ROWS.keys():
        raise ValueError("Inconsistent MTP vocab trace")
    projection = head_bytes(next(iter(heads), None), next(iter(modes), None))
    return len(samples)*2401189888, (dropped + sum(p is not None for s, _ in samples for p in s))*projection


def stage_times(lines):
    """Attribute serial MTP wall time in microseconds, including paid but discarded proposals."""
    totals = dict(cache=0, draft=0, sample=0, accepted=0, rejected=0, dropped=0)
    offered = []
    draft = sample = None
    started = False
    for line in lines:
        if line.startswith("QROX_MTP_US "):
            _, stage, count, us = line.split()
            us = int(us)
            if us < 0 or int(count) < 1:
                raise ValueError("Invalid timing")
            if stage == "cache":
                if started:  # exclude prompt catch-up
                    totals["cache"] += us
                continue
            if stage == "draft" and draft is None and int(count) == 1:
                draft = us
                started = True
            elif stage == "sample" and draft is not None and sample is None and int(count) == len(offered)+1:
                sample = us
            else:
                raise ValueError("Expected serial draft then sample")
            totals[stage] += us
        elif line.startswith(("QROX_MTP_STEP ", "QROX_MTP_DROP ")):
            if draft is None or sample is None:
                raise ValueError("Missing MTP timings")
            if line.startswith("QROX_MTP_DROP "):
                totals["dropped"] += draft + sample
            else:
                offered.append(draft + sample)
            draft = sample = None
        elif line.startswith("QROX_MTP_SUFFIX "):
            _, depth, count = line.split()
            if int(depth) != len(offered) or not 1 <= int(count) <= 14:
                raise ValueError("Invalid timed suffix")
            offered.extend([0] * int(count))
        elif line.startswith("QROX_MTP_ACCEPT "):
            n = int(line.split()[2])
            if not 0 <= n <= len(offered):
                raise ValueError("Invalid timing feedback")
            totals["accepted"] += sum(offered[:n])
            totals["rejected"] += sum(offered[n:])
            offered.clear()
    if not started or offered or draft is not None or sample is not None:
        raise ValueError("Missing or incomplete serial MTP timing trace")
    return totals


def cache_stats(lines):
    """Count post-prompt catch-up work in a serial timing trace."""
    calls = rows = kept = 0
    started = first_drop = False
    offered = pending = 0
    for line in lines:
        if line.startswith("QROX_MTP_US draft "):
            if pending:
                raise ValueError("Missing verification cache update")
            started = True
            first_drop = False
        elif line.startswith("QROX_MTP_STEP "):
            offered += 1
        elif line.startswith("QROX_MTP_SUFFIX "):
            offered += int(line.split()[2])
        elif line.startswith("QROX_MTP_DROP "):
            first_drop = started and line.split()[2] == "1"
        elif line.startswith("QROX_MTP_KEPT "):
            if not started or pending or not (first_drop or offered) or line.strip() != "QROX_MTP_KEPT 1":
                raise ValueError("Expected one retained row per draft round")
            kept += 1
            pending = -1 if offered else 0
            first_drop = False
        elif line.startswith("QROX_MTP_KEPT_VERIFY "):
            if pending != -1 or int(line.split()[1]) != offered + 1:
                raise ValueError("Unexpected retained verification width")
            pending = offered
        elif started and line.startswith("QROX_MTP_US cache "):
            width = int(line.split()[2])
            if pending and width != pending:
                raise ValueError("Verification must replay all rows after the first")
            first_drop = False
            pending = offered = 0
            calls += 1
            rows += width
    if pending:
        raise ValueError("Incomplete verification cache update")
    return dict(calls=calls, rows=rows, kept=kept)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--confidence", action="store_true", help="Bin offered tokens by confidence and prefix match")
    parser.add_argument("--timing", action="store_true", help="Serial QROX_MTP_TIMING and QROX_MTP_TRACE stage totals")
    parser.add_argument("--native-sweep", type=Path, help="EPYC decode workflow results for a fixed single-sequence trace")
    parser.add_argument("--widths", type=Path, help="Q8 stream sweep for single-sequence traces")
    parser.add_argument("--expert-slots", action="store_true", help="Count Qwen4 routed selections in serial MTP verification and fallback")
    parser.add_argument("--q8-passes", action="store_true", help="Estimate logical Qwen4 target Q8 and draft output bytes for serial MTP")
    parser.add_argument("--generated", type=int, help="Fixed output length of one greedy request including the first token")
    args = parser.parse_args()
    with args.log.open() as stream:
        samples = list(rounds(stream))
    if not samples:
        parser.error("No MTP rounds found")
    if args.native_sweep or args.timing or args.widths or args.expert_slots or args.q8_passes or args.generated is not None:
        with args.log.open() as stream:
            if len({line.split()[1] for line in stream if line.startswith(("QROX_MTP_STEP ", "QROX_MTP_SKIP ", "QROX_MTP_DROP "))}) != 1:
                parser.error("Use a single-sequence trace for projection costs")
    if args.generated is not None:
        try:
            samples = account_for_tail(samples, args.generated)
        except ValueError as error:
            parser.error(str(error))
    copied = sum(s.count(None) for s, _ in samples)
    if copied:
        print("suffix_copied", copied, "suffix_accepted", sum(s[:n].count(None) for s, n in samples))
    if args.native_sweep:
        if args.generated is None:
            parser.error("--native-sweep requires --generated to count the final token")
        try:
            totals = native_projection_ms(samples, args.native_sweep.read_text().splitlines())
        except (KeyError, ValueError) as error:
            parser.error(str(error))
        print("target_q8_ms (fixed rounds, excludes drafting and experts)", totals)
    if args.confidence:
        print("confidence_min accepted first_miss after_miss")
        for i, counts in enumerate(confidence_bins(samples)):
            print(i/10, *counts)
        print("deep_min skipped_rows lost_accepts (fixed rounds)")
        for threshold in (.95, .99, .995, .999, .9999):
            print(threshold, *deep_cut(samples, threshold))
    if args.timing:
        lines = args.log.read_text().splitlines()
        print("stage_us", stage_times(lines))
        print("cache", cache_stats(lines))
    if args.expert_slots:
        if args.generated is None:
            parser.error("--expert-slots requires --generated to count the final token")
        print("target_expert_slots", expert_slots(samples, args.log.read_text().splitlines()))
    if args.q8_passes:
        target, draft = q8_pass_bytes(samples, args.log.read_text().splitlines())
        print("target_width_counts", dict(sorted(Counter(1 + len(s) for s, _ in samples).items())))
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
    with args.log.open() as stream:
        drops = [line for line in stream if line.startswith("QROX_MTP_DROP ")]
    first = sum(int(line.split()[2]) == 1 for line in drops)
    print("rounds", len(samples), "draft_free", sum(not s for s, _ in samples) - first, "dropped", len(drops))
    for i in range(max(len(s) for s, _ in samples)):
        print("depth", i + 1, "accepted", sum(n > i for _, n in samples),
              "offered", sum(len(s) > i for s, _ in samples))
    print("threshold skipped_rows lost_accepts (fixed rounds)")
    for threshold in (.25, .5, .7, .8, .9, .95, .99):
        print(threshold, *continuation(samples, threshold))
    print("prefix_threshold skipped_rows lost_accepts (fixed rounds)")
    for threshold in (.25, .5, .7, .8, .9, .95, .99):
        print(threshold, *continuation(samples, threshold, cumulative=True))


if __name__ == "__main__":
    main()
