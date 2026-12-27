"""Aggregate qrox worker-zero timings including barrier waits."""
import argparse
from collections import Counter
import fileinput
import math
import statistics


def parse_op(line):
    _, key, n, us = line.split()
    return key, int(n), int(us)


def operations(lines):
    for line in lines:
        if line.startswith("QROX_OP "):
            yield parse_op(line)


def decode_graphs(lines, expected):
    """One Qwen4 request, no speculative decoding. ADD starts each graph
    in the pinned ggml enum order. Reject mismatched or partial shapes."""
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
    if expected <= 0 or len(graphs) <= expected:
        raise ValueError("Expected prompt plus decode graphs")
    if not any(k.startswith("Q8_QKV_GATE_B") and k != "Q8_QKV_GATE_B1"
               for k, _, _ in graphs[-expected-1]):
        raise ValueError("Missing multi-token prompt immediately before decode")
    required = {"Q8_QKV_GATE_B1": 30, "Q8_OUT_PROJ_B1": 40, "Q8_OUTPUT_B1": 1}
    for graph in graphs[-expected:]:
        counts = Counter()
        for key, n, us in graph:
            counts[key] += n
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="*")
    parser.add_argument("--decode-steps", type=int, help="single Qwen4 request, generated tokens minus one")
    args = parser.parse_args()
    with fileinput.input(files=args.files or ["-"]) as lines:
        if args.decode_steps is None:
            report([operations(lines)], False)
        else:
            if len(args.files) > 1:
                parser.error("use one log per decode analysis")
            try:
                report(decode_graphs(lines, args.decode_steps), True)
            except ValueError as e:
                parser.error(str(e))
