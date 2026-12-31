"""Aggregate qrox worker-zero timings including barrier waits."""
import argparse
from collections import Counter
import fileinput
import math
import re
import statistics


def six_launch_us(lines):
    """Relative slot launch times from one timestamped llama-server run."""
    times = {}
    for line in lines:
        m = re.match(r"^(\d+)\.(\d\d)\.(\d{3})\.(\d{3})\s+\w+ slot launch_slot_:\s+id\s+(\d+) .*processing task", line)
        if not m:
            continue
        minutes, seconds, ms, us, slot = map(int, m.groups())
        if slot in times or seconds >= 60:
            raise ValueError("Expected one valid launch timestamp per slot")
        times[slot] = ((minutes * 60 + seconds) * 1000 + ms) * 1000 + us
    if set(times) != set(range(6)):
        raise ValueError("Expected timestamped launches of slots 0 through 5")
    first = min(times.values())
    return [times[i] - first for i in range(6)]


def parse_op(line):
    _, key, n, us = line.split()
    return key, int(n), int(us)


def operations(lines):
    for line in lines:
        if line.startswith("QROX_OP "):
            yield parse_op(line)


def split_graphs(lines):
    """Older traces use ADD as the first op in pinned ggml enum order."""
    graphs = []
    graph = []
    marked = active = False
    for line in lines:
        if line.rstrip() == "QROX_GRAPH_BEGIN":
            if active or graph:
                raise ValueError("Overlapping graphs")
            marked = active = True
        elif line.rstrip() == "QROX_GRAPH_END":
            if not active or not graph:
                raise ValueError("Unexpected graph end")
            graphs.append(graph)
            graph = []
            active = False
        elif line.startswith("QROX_OP "):
            if marked and not active:
                raise ValueError("Operation outside graph")
            record = parse_op(line)
            if not marked and record[0] == "ADD" and graph:
                graphs.append(graph)
                graph = []
            graph.append(record)
    if active:
        raise ValueError("Truncated final graph")
    if graph:
        graphs.append(graph)
    return graphs


def qsa_profile(lines):
    """Contiguous Qwen4 QSA phases, including the initial graph if present."""
    phases = []
    for i, graph in enumerate(split_graphs(lines)):
        counts, times = Counter(), Counter()
        for key, n, us in graph:
            counts[key] += n
            times[key] += us
        keys = ("MM_bf16_2048x128", "MM_bf16_2048x512", "LIGHTNING_INDEXER", "TOP_K")
        k, q, rank, picks = (counts[key] for key in keys)
        if k != 10 or picks != k or q != rank or rank not in (0, k):
            raise ValueError(f"Expected ten Qwen4 BF16 keys and top-k operations with zero or ten rankings in graph {i}")
        mode = "ranked" if rank else "all"
        if not phases or phases[-1][2] != mode:
            phases.append([i, i, mode, 0, 0, 0, 0])
        phases[-1][1] = i
        for j, key in enumerate(keys, 3):
            phases[-1][j] += times[key]
    if not phases:
        raise ValueError("No QSA graphs")
    return phases


def wide_gate_count(counts):
    """Retain the six-slot prompt classifier across old and new trace formats."""
    active = [counts["Q8_QKV_GATE_B" + w] for w in ("7_PLUS", "7", "8", "9_PLUS")
              if counts["Q8_QKV_GATE_B" + w]]
    if len(active) > 1:
        raise ValueError("Mixed Qwen4 projection widths")
    return sum(active)


def dense_counts(graph, linear=30, depth=40):
    """Validate Qwen4 linear projections using the remaining Q8 attention output for batch width."""
    counts = Counter()
    for key, n, _ in graph:
        counts[key] += n
    for kind in ("q4_0", "q5_0"):
        fused = counts[f"MM_{kind}_2048x12288"]
        out = counts[f"MM_{kind}_4096x2048"]
        if not fused:
            continue
        widths = [key[len("Q8_OUT_PROJ_"):] for key in counts if key.startswith("Q8_OUT_PROJ_")]
        if len(widths) != 1 or fused != linear or out not in (0, linear):
            raise ValueError("Invalid selective Qwen4 projection counts")
        width = widths[0]
        if counts["Q8_OUT_PROJ_" + width] + out != depth or counts["Q8_QKV_GATE_" + width]:
            raise ValueError("Mixed or incomplete linear projection trace")
        # Only normalize counts used for shape validation. Timings retain the raw dtype keys.
        counts["Q8_QKV_GATE_" + width] += fused
        counts["Q8_OUT_PROJ_" + width] += out
    return counts


def io_profile(lines, skip_blocks=""):
    skipped = set(skip_blocks.split(",")) if skip_blocks else set()
    if not skipped <= {str(i) for i in range(1,39)} or (skipped and len(skipped)!=len(skip_blocks.split(","))):
        raise ValueError("expected distinct skipped blocks 1..38")
    linear = 30 - sum(int(i)%4 != 3 for i in skipped)
    lines = list(lines)
    graphs = split_graphs(lines)
    units = None
    rows = []
    active = False
    for line in lines:
        if line.rstrip() == "QROX_GRAPH_BEGIN":
            active = True
            sample = advice = None
        elif line.startswith("QROX_READAHEAD "):
            if not active or advice is not None:
                raise ValueError("Unexpected readahead record")
            _, calls, errors = line.split()
            advice = int(calls), int(errors)
            if not 0 <= advice[1] <= advice[0]:
                raise ValueError("Invalid readahead counters")
        elif line.startswith("QROX_IO "):
            if not active or sample is not None:
                raise ValueError("Unexpected I/O record")
            _, faults, reads, f, r = line.split()
            pair = faults, reads
            if pair not in (("pageins", "bytes"), ("majflt", "inblock")) or (units and units != pair):
                raise ValueError("Invalid or inconsistent I/O units")
            units = pair
            sample = int(f), int(r)
            if min(sample) < 0:
                raise ValueError("Negative I/O counter")
        elif line.rstrip() == "QROX_GRAPH_END":
            if sample is None:
                raise ValueError("Missing I/O record")
            active = False
            graph = graphs[len(rows)]
            counts = dense_counts(graph, linear, 40 - len(skipped))
            n = wide_gate_count(counts)
            if skipped:
                outputs = [key[len("Q8_OUT_PROJ_"):] for key in counts if key.startswith("Q8_OUT_PROJ_")]
                if (len(outputs) != 1 or counts["Q8_OUT_PROJ_"+outputs[0]] != 40-len(skipped)
                        or counts["Q8_QKV_GATE_"+outputs[0]] != linear):
                    raise ValueError("projection counts do not match skipped blocks")
            if n not in (0, linear):
                raise ValueError("Incomplete Qwen4 prompt graph")
            rows.append((len(rows), "B7+" if n else "other", sum(t for _, _, t in graph), *sample, *(advice or (0, 0))))
    if not rows or len(rows) != len(graphs):
        raise ValueError("Expected marked graphs with QROX_TRACE_IO=1")
    return units, rows


def expert_placement(lines, steps):
    """Placement and cost per ordinary decode graph, including process-wide I/O."""
    lines = list(lines)
    graphs = decode_graphs(lines, steps)
    units, counters = io_profile(lines)
    banks = []
    active = False
    for line in lines:
        if line.rstrip() == "QROX_GRAPH_BEGIN":
            active = True
            record = None
        elif line.startswith("QROX_BANKS "):
            if not active or record is not None:
                raise ValueError("Unexpected expert placement")
            record = tuple(map(int, line.split()[1:]))
            if len(record) != 6 or min(record) < 0:
                raise ValueError("Invalid expert placement")
        elif line.rstrip() == "QROX_GRAPH_END":
            if record is None:
                raise ValueError("Missing expert placement")
            banks.append(record)
            active = False
    if len(set(banks[-steps:])) != 1:
        raise ValueError("Placement changed during generation")
    layout = banks[-1]
    if sum(layout[:3]) != 80 or sum(layout[3:]) != 40:
        raise ValueError("Expected separate gate, up and down for 40 layers")
    result = dict(zip(("gate_up_mapped", "gate_up_repacked", "gate_up_other",
                       "down_mapped", "down_repacked", "down_other"), layout))
    for name, prefix, calls in (("gate_up", "EXPERT_GATE_UP_", 80),
                                ("down", "EXPERT_DOWN_", 40), ("head", "Q8_OUTPUT_", 1)):
        if any(sum(n for key, n, _ in g if key.startswith(prefix)) != calls for g in graphs):
            raise ValueError("Incomplete expert or output trace")
        result[name + "_us"] = sum(us for g in graphs for key, _, us in g if key.startswith(prefix)) / steps
    for index, unit in enumerate(units, 3):
        result[unit] = sum(r[index] for r in counters[-steps:]) / steps
    return result


def shared_routes(lines, *, timings=False):
    """Each routed layer logs once before the CPU reports its graph."""
    lines = list(lines)
    graphs = split_graphs(lines)
    rows, pending = [], []
    index = 0
    width = None
    widths = set()
    for line in lines:
        if line.startswith("QROX_HISTORY_WIDTH "):
            if width is not None:
                raise ValueError("Duplicate sequence width")
            width = int(line.split()[1])
        elif line.startswith("QROX_SHARED "):
            n, before, after, slots = map(int, line.split()[1:])
            if not (n >= 32 and 0 < after <= before <= 256 and n <= slots <= 6*n):
                raise ValueError("Invalid shared routing record")
            if width is not None and (width <= 0 or n % width):
                raise ValueError("Invalid sequence width")
            widths.add(width)
            width = None
            pending.append((n, before, after, slots))
        elif line.rstrip() == "QROX_GRAPH_BEGIN":
            if width is not None or len(widths) > 1:
                raise ValueError("Inconsistent sequence widths")
            widths.clear()
            if pending:
                if (len(pending) not in (39, 40) or len({r[0] for r in pending}) != 1 or
                        wide_gate_count(dense_counts(graphs[index])) != 30):
                    raise ValueError("Incomplete or duplicate shared prompt routes")
                row = (index, len(pending), *map(sum, zip(*pending)))
                if timings:
                    # Large hint verification graphs can look like prefill.
                    # Attribute only graphs that actually ran prompt routing.
                    graph = graphs[index]
                    expert = sum(us for key, _, us in graph if key.startswith("EXPERT_"))
                    q8 = sum(us for key, _, us in graph if key.startswith("Q8_"))
                    row += (expert, q8, sum(us for _, _, us in graph))
                rows.append(row)
                pending.clear()
            index += 1
    if pending or width is not None or not rows:
        raise ValueError("Missing or unterminated shared prompt routes")
    return rows


def prompt_graphs(lines):
    """B>6 excludes ordinary decode for runs with at most six slots and no speculation."""
    graphs = []
    for graph in split_graphs(lines):
        n = wide_gate_count(dense_counts(graph))
        if n and n != 30:
            raise ValueError("Incomplete Qwen4 prompt graph")
        if n:
            graphs.append(graph)
    if not graphs:
        raise ValueError("Missing or incomplete Qwen4 prompt graph")
    return graphs


def verify_graphs(lines):
    """Full Qwen4 multi-column target passes in a single speculative request."""
    selected = []
    for graph in split_graphs(lines):
        widths = [k[-1] for k, n, _ in graph if re.fullmatch(r"Q8_OUTPUT_B[2-6]", k) and n]
        if not widths:
            continue
        counts = dense_counts(graph)
        width = widths[0]
        if len(widths) != 1 or any(counts[f"Q8_{key}_B{width}"] != n for key, n in
                                   (("OUTPUT", 1), ("QKV_GATE", 30), ("OUT_PROJ", 40))):
            raise ValueError("Incomplete multi-column target graph")
        selected.append(graph)
    if not selected:
        raise ValueError("Missing Qwen4 verification graphs with 2 to 6 output columns")
    return selected


def decode_graphs(lines, expected):
    """One Qwen4 request, no speculative decoding. Reject mismatched or partial shapes."""
    graphs = split_graphs(lines)
    if expected <= 0 or len(graphs) <= expected:
        raise ValueError("Expected prompt plus decode graphs")
    if not any(k.startswith("Q8_QKV_GATE_B") and k != "Q8_QKV_GATE_B1"
               for k in dense_counts(graphs[-expected-1])):
        raise ValueError("Missing multi-token prompt immediately before decode")
    required = {"Q8_QKV_GATE_B1": 30, "Q8_OUT_PROJ_B1": 40, "Q8_OUTPUT_B1": 1}
    for graph in graphs[-expected:]:
        counts = dense_counts(graph)
        if graph[0][0] != "ADD" or any(counts[k] != n for k, n in required.items()):
            raise ValueError("Incomplete or non-single Qwen4 decode graph")
    return graphs[-expected:]


def report(graphs, distribution):
    calls, micros = Counter(), Counter()
    steps = []
    for graph in graphs:
        step = Counter()
        for key, n, us in graph:
            calls[key] += n
            micros[key] += us
            step[key] += us
        steps.append(step)
    total = sum(micros.values())
    if not total:
        raise SystemExit("Missing trace data. Run qrox with QROX_TRACE=1.")
    print("op calls total_ms avg_us percent" + (" step_p50_us step_p95_us" if distribution else ""))
    for key, us in micros.most_common():
        extra = []
        if distribution:
            values = sorted(step[key] for step in steps)
            extra = [statistics.median(values), values[math.ceil(.95*len(values))-1]]
        print(key, calls[key], round(us/1000,2), round(us/calls[key],2), round(100*us/total,2), *extra)


def q8_reuse(lines):
    """Count actual matrix columns including padding and the no-saving fallback."""
    groups = {}
    for line in lines:
        if not line.startswith("QROX_REUSE_Q8 "):
            continue
        k, rows, n, used = map(int, line.split()[1:])
        if not (0 < k <= 8192 and k % 32 == 0 and 256 <= rows <= 12288 and
                32 <= n <= 1024 and 2 <= used <= n and (used == n or 8*used <= 7*n)):
            raise ValueError("Invalid Q8 compaction counters")
        totals = groups.setdefault((k, rows), [0, 0, 0, 0])
        totals[0] += 1
        totals[1] += used < n
        totals[2] += n
        totals[3] += used
    if not groups:
        raise ValueError("No Q8 compaction events")
    return [(k, rows, *counts) for (k, rows), counts in sorted(groups.items())]


def prompt_costs(lines):
    """Amdahl estimates on traced B>6 operations, with all other times held fixed."""
    costs = Counter()
    for graph in prompt_graphs(lines):
        for key, _, us in graph:
            if us < 0:
                raise ValueError("Negative operation duration")
            group = next((prefix for prefix in ("EXPERT", "Q8", "MM_bf16", "MM")
                          if key.startswith(prefix + "_")), "other")
            costs[group] += us
    total = sum(costs.values())
    if not total or not costs["EXPERT"]:
        raise ValueError("Need QROX_TRACE=types with timed expert operations")
    for key, us in costs.most_common():
        yield key, us, us/total, total/(total - us/2), total/(total-us) if total > us else math.inf


def ffn_changes(lines, blocks=False):
    marker = "QROX_BLOCK_CHANGE " if blocks else "QROX_FFN_CHANGE "
    tokens, delta, energy = Counter(), Counter(), Counter()
    for line in lines:
        if not line.startswith(marker):
            continue
        _, layer, nt, d, e = line.split()
        i = int(layer)
        if int(nt) <= 0:
            raise ValueError("nonpositive token count")
        tokens[i] += int(nt)
        delta[i] += float(d)
        energy[i] += float(e)
    if set(tokens) != set(range(39)) or len(set(tokens.values())) != 1:
        raise ValueError("need a complete " + ("QROX_BLOCK_PROFILE" if blocks else "QROX_FFN_PROFILE") + "=1 run with no skipped layers")
    if any(not math.isfinite(x) or x <= 0 for x in energy.values()) or any(
            not math.isfinite(x) or x < 0 for x in delta.values()):
        raise ValueError("invalid residual energy")
    return sorted((math.sqrt(delta[i] / energy[i]), i, tokens[i]) for i in tokens)


def ffn_plan(lines, aggressive=False):
    """Rank on a separate calibration prompt, leaving the last layer at full width."""
    budgets = [8] * 40
    for rank, (_, layer, count) in enumerate(ffn_changes(lines)):
        if count <= 0:
            raise ValueError("Missing calibration tokens")
        budgets[layer] = 2 if aggressive and rank < 16 else 4 if rank < 30 else 6
    return "".join(map(str, budgets))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="*")
    parser.add_argument("--skip-blocks", default="", help="match workload.py --skip-blocks for --io")
    phase = parser.add_mutually_exclusive_group()
    phase.add_argument("--qsa", action="store_true", help="profile Qwen4 BF16 QSA phases with TOP_K")
    phase.add_argument("--q8-reuse", action="store_true", help="summarize native --reuse-q8 matrix columns and MACs")
    phase.add_argument("--prompt-costs", action="store_true", help="group B>6 timings and estimate isolated speedups")
    phase.add_argument("--shared-routes", action="store_true", help="summarize --prompt-shared or --prompt-history routing per graph")
    phase.add_argument("--expert-placement", type=int, metavar="STEPS", help="mean decode costs and buffer counts from --trace-io")
    phase.add_argument("--io", action="store_true", help="per-graph process I/O counters and traced operation time")
    phase.add_argument("--six-launch", action="store_true", help="time between the first and last slot launch")
    phase.add_argument("--ffn-plan", choices=("balanced", "aggressive"), help="derive an experimental 40-layer --prompt-plan from FFN profiling")
    phase.add_argument("--block-change", action="store_true", help="rank whole blocks by relative residual change")
    phase.add_argument("--ffn-change", action="store_true", help="rank prompt layers by relative FFN residual change")
    phase.add_argument("--prompt-batches", action="store_true",
                       help="Qwen4 batches above six tokens, including mixed prefill and decode")
    phase.add_argument("--verify-batches", action="store_true",
                       help="single speculative request, full Qwen4 target graphs with 2 to 6 output columns")
    phase.add_argument("--decode-steps", type=int, help="single Qwen4 request, generated tokens minus one")
    args = parser.parse_args()
    if args.skip_blocks and not args.io:
        parser.error("--skip-blocks requires --io")
    with fileinput.input(files=args.files or ["-"]) as lines:
        if args.qsa:
            try:
                phases = qsa_profile(lines)
            except ValueError as e:
                parser.error(str(e))
            print("first last mode key_us query_us index_us top_k_us")
            for record in phases:
                print(*record)
        elif args.q8_reuse:
            try:
                matrix_counts = q8_reuse(lines)
            except ValueError as e:
                parser.error(str(e))
            print("k rows calls compacted input_columns computed_columns")
            before = after = 0
            for record in matrix_counts:
                print(*record)
                k, rows, _, _, n, used = record
                before += k*rows*n
                after += k*rows*used
            print(f"mac_before={before} mac_after={after} saved={1-after/before:.3%}")
        elif args.prompt_costs:
            try:
                print("group seconds share half_time_speedup zero_time_speedup")
                for key, us, share, half, zero in prompt_costs(lines):
                    print(f"{key} {us/1e6:.3f} {share:.2%} {half:.3f} {zero:.3f}")
            except ValueError as e:
                parser.error(str(e))
        elif args.shared_routes:
            try:
                rows = shared_routes(lines, timings=True)
            except ValueError as e:
                parser.error(str(e))
            print("graph layers token_layers experts_before experts_after slots_after expert_us q8_us op_us")
            for row in rows:
                print(*row)
            _, tokens, before, after, slots, expert, q8, ops = map(sum, zip(*(r[1:] for r in rows)))
            print(f"routed_expert_us={expert} routed_q8_us={q8} routed_op_us={ops}")
            print(f"experts_remaining={after/before:.3%} mean_slots={slots/tokens:.3f}")
        elif args.expert_placement is not None:
            if len(args.files) > 1:
                parser.error("use one log per placement analysis")
            try:
                for key, value in expert_placement(lines, args.expert_placement).items():
                    print(key, value)
            except ValueError as e:
                parser.error(str(e))
        elif args.io:
            if len(args.files) > 1:
                parser.error("use one log per I/O analysis")
            try:
                units, rows = io_profile(lines, args.skip_blocks)
            except ValueError as e:
                parser.error(str(e))
            print("graph batch op_us", *units, "advised failed")
            for row in rows:
                print(*row)
        elif args.six_launch:
            if len(args.files) > 1:
                parser.error("use one log per launch analysis")
            try:
                offsets = six_launch_us(lines)
            except ValueError as e:
                parser.error(str(e))
            print("slot_offsets_us", *offsets)
            print("launch_spread_us", max(offsets))
        elif args.ffn_plan:
            try:
                print(ffn_plan(lines, args.ffn_plan == "aggressive"))
            except ValueError as e:
                parser.error(str(e))
        elif args.ffn_change or args.block_change:
            try:
                changes = ffn_changes(lines, args.block_change)
            except ValueError as e:
                parser.error(str(e))
            print("layer tokens relative_l2")
            for ratio, layer, count in changes:
                print(layer, count, f"{ratio:.8g}")
        elif args.decode_steps is None and not args.prompt_batches and not args.verify_batches:
            report([operations(lines)], False)
        else:
            if len(args.files) > 1:
                parser.error("use one log per phase analysis")
            try:
                if args.verify_batches:
                    report(verify_graphs(lines), True)
                else:
                    report(prompt_graphs(lines) if args.prompt_batches else decode_graphs(lines, args.decode_steps), True)
            except ValueError as e:
                parser.error(str(e))
