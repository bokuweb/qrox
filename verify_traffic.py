"""Count logical weight reads for a single greedy Qwen4 MTP decode."""
import argparse
import json
from pathlib import Path

from trace import decode_graphs, io_profile, split_graphs
from decode_routes import sizes
from mtp_profile import account_for_tail, q8_pass_bytes, rounds


def expert_traffic(lines, samples, sizes_by_layer, *, ordinary=False):
    # Exclude the prompt (its last chunk may also have <= 8 rows).
    started = ordinary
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


def target_io(lines, samples, *, ordinary=False):
    """Count OS I/O only inside the main model passes, including one-column fallback."""
    first = next((i for i, line in enumerate(lines) if line.startswith(
        ("QROX_MTP_STEP ", "QROX_MTP_DROP ", "QROX_MTP_SKIP "))), None)
    if ordinary:
        first = 0
    if first is None:
        raise ValueError("Missing first draft decision")
    tail = lines[first:]
    units, rows = io_profile(tail)
    graphs = split_graphs(tail)
    selected = []
    pending = layers = 0
    for line in tail:
        if line.startswith("QROX_VERIFY_ROUTE "):
            _, layer, _, count = line.split()
            if int(layer) != layers:
                raise ValueError("Unexpected route order inside target graph")
            layers += 1
            pending += int(count)
        elif line.rstrip() == "QROX_GRAPH_BEGIN":
            if layers not in (0, 40):
                raise ValueError("Incomplete target routes")
            selected.append(pending)
            pending = layers = 0
    if layers or sum(bool(n) for n in selected) != len(samples):
        raise ValueError("Expected one routed target graph per round")
    totals = dict.fromkeys((*units, "advised", "failed", "active", "expert_us", "target_us"), 0)
    index = 0
    for active, graph, row in zip(selected, graphs, rows):
        if not active:
            continue
        width = len(samples[index][0]) + 1
        keys = {"Q8_QKV_GATE_B" + (str(width) if width <= 8 else "9_PLUS")}
        if width >= 7:
            keys.add("Q8_QKV_GATE_B7_PLUS")  # Historical traces combined all wide passes.
        if sum(n for op, n, _ in graph if op in keys) != 30:
            raise ValueError("Unexpected target graph width")
        index += 1
        _, _, us, faults, reads, calls, errors = row
        totals[units[0]] += faults
        totals[units[1]] += reads
        totals["advised"] += calls
        totals["failed"] += errors
        totals["active"] += active
        totals["target_us"] += us
        totals["expert_us"] += sum(t for op, _, t in graph if op.startswith(("EXPERT_", "FUSED_SWIGLU")))
    return totals


def decode_tail(lines, generated):
    if any(line.startswith("QROX_MTP_") for line in lines):
        raise ValueError("Expected ordinary decode without MTP")
    decode_graphs(lines, generated - 1)
    ends = [i for i, line in enumerate(lines) if line.rstrip() == "QROX_GRAPH_END"]
    if len(ends) < generated:
        raise ValueError("Expected marked prompt and decode graphs")
    return lines[ends[-generated]+1:]


def summarize(lines, generated, shards, *, ordinary=False):
    if ordinary:
        lines = decode_tail(lines, generated)
        samples = [([], 0)] * (generated - 1)
        draft = 0
    else:
        samples = account_for_tail(list(rounds(lines)), generated)
        _, draft = q8_pass_bytes(samples, lines)
    dense, expert = sizes(shards)
    used, upper = expert_traffic(lines, samples, expert, ordinary=ordinary)
    result = dict(rounds=len(samples), rows=sum(len(s)+1 for s, _ in samples),
                baseline_bytes=(generated - 1) * (dense + 8 * sum(expert)),
                dense_bytes=dense * len(samples), expert_unique_bytes=used,
                expert_unshared_bytes=upper, draft_head_bytes=draft,
                combined_bytes=dense * len(samples) + used + draft)
    if any(line.startswith("QROX_IO ") for line in lines):
        result["target_io"] = target_io(lines, samples, ordinary=ordinary)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("shards", type=Path, nargs="+")
    parser.add_argument("--generated", required=True, type=int)
    parser.add_argument("--ordinary", action="store_true", help="marked single-request decode without MTP")
    args = parser.parse_args()
    print(json.dumps(summarize(args.log.read_text().splitlines(), args.generated, args.shards, ordinary=args.ordinary)))
