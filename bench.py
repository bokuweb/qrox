"""Paired, alternating runs of the same llama-batched-bench workload."""
import argparse
import json
import os
import re
import statistics
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def packed_widths():
    value = os.getenv("QROX_Q8_PACKED_BATCH", "")
    if value == "1":
        return {7, 8}
    return set(map(int, value)) if re.fullmatch("[2-8]+", value) else set()


def measure(variant, config, threads):
    model = config.model
    context = max(4096, max(config.parallel) * (config.prompt + config.generate + 256))
    binary = ROOT / "build" / variant / "bin" / "llama-batched-bench"
    args = [str(binary), "-m", str(model), "-ngl", "0", "-t", str(threads),
            "-tb", str(threads), "-c", str(context), "-npp", str(config.prompt), "-ntg", str(config.generate),
            "-npl", ",".join(map(str, config.parallel)), "--output-format", "jsonl"]
    p = subprocess.run(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    packed = p.stdout.count("QROX_PACKED_Q5 ")
    packed4 = p.stdout.count("QROX_PACKED_Q4 ")
    if not p.returncode and variant == "qrox" and os.getenv("QROX_PACK") == "1":
        if not packed:
            raise RuntimeError("No Q5_K tensors repacked. Check model, VNNI support and build.")
        if os.getenv("QROX_Q4") == "1" and not packed4:
            raise RuntimeError("No Q4_K tensors repacked. Check model and build.")
    rows = []
    for line in p.stdout.splitlines():
        if '{"n_kv_max"' in line:
            row, _ = json.JSONDecoder().raw_decode(line[line.index('{"n_kv_max"'):])
            row["packed_tensors"] = packed+packed4
            row["packed_q4"] = packed4
            rows.append(row)
    if p.returncode or sorted(r["pl"] for r in rows) != sorted(config.parallel):
        raise RuntimeError(p.stdout[-3000:])
    # Announcements are emitted once per process and shape, across all trials.
    active = {(int(b), int(k)) for b, k in re.findall(
        r"qrox: Rust Qwen Q8 dense active \(([78]) columns\) width=(\d+)", p.stdout)}
    packed_active = set(map(int, re.findall(r"qrox: Rust packed Q8 active \(([2-8]) columns\)", p.stdout)))
    for row in rows:
        b = row["pl"]
        row["packed_batch_observed"] = b in packed_active
        row["packed_batch_requested"] = variant == "qrox" and b in packed_widths()
        if config.require_packed_batch and row["packed_batch_requested"] and b not in packed_active:
            raise RuntimeError(f"No Rust packed Q8 activation for {b} columns. Check layout and VNNI.")
        flag = {7: "QROX_Q8_SEVEN", 8: "QROX_Q8_EIGHT"}.get(b)
        requested = variant == "qrox" and flag is not None and os.getenv(flag) == "1"
        widths = sorted(k for columns, k in active if columns == b)
        row["qwen_q8_requested"] = requested
        row["qwen_q8_observed_widths"] = widths
        if requested and config.require_qwen_q8 and widths != [2048, 4096]:
            raise RuntimeError(f"{flag} requested but observed widths {widths}. Check repacking and VNNI.")
        if (row["pp"], row["tg"], row["n_threads"], row["n_gpu_layers"]) != (config.prompt, config.generate, threads, 0):
            raise ValueError(row)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("--threads", type=int, nargs="+", default=[8, 16, 24, 32])
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--out", type=Path, default=Path("build/results.jsonl"))
    parser.add_argument("--parallel", type=int, nargs="+", default=[1, 2, 4, 6, 8])
    parser.add_argument("--prompt", type=int, default=256)
    parser.add_argument("--generate", type=int, default=128)
    parser.add_argument("--require-qwen-q8", action="store_true",
                        help="Require activation logs for both input widths at each requested Qwen batch size")
    parser.add_argument("--require-packed-batch", action="store_true",
                        help="Require Rust packed Q8 activation for each selected width in --parallel")
    a = parser.parse_args()
    if a.require_packed_batch and not packed_widths().intersection(a.parallel):
        parser.error("Select widths with QROX_Q8_PACKED_BATCH and include them in --parallel")
    if a.require_qwen_q8 and not any(b in a.parallel and os.getenv(key) == "1"
            for b, key in [(7, "QROX_Q8_SEVEN"), (8, "QROX_Q8_EIGHT")]):
        parser.error("Enable QROX_Q8_SEVEN=1 or QROX_Q8_EIGHT=1 and include its batch size")
    if (min(a.parallel + [a.prompt, a.generate]) < 1 or len(set(a.parallel)) != len(a.parallel)
            or len(set(a.threads)) != len(a.threads)):
        parser.error("Use positive lengths and unique thread and parallel counts")
    if not a.model.is_file() or a.runs < 1 or min(a.threads) < 1:
        parser.error("Check model, runs and threads")
    scores = {}
    with a.out.open("x") as f:
        for t in a.threads:
            for i in range(a.runs):
                for variant in (["base", "qrox"] if i % 2 == 0 else ["qrox", "base"]):
                    print(f"{variant} threads={t} run={i+1}", flush=True)
                    for r in measure(variant, a, t):
                        print(json.dumps(dict(r, variant=variant, run=i+1)), file=f, flush=True)
                        for metric in ("speed_tg", "speed_pp", "t"):
                            scores.setdefault((variant, r["pl"], t, metric), []).append(r[metric])
    for pl in a.parallel:
        for metric, unit in (("speed_tg", "decode tok/s"), ("speed_pp", "prefill tok/s"),
                             ("t", "total s")):
            if len(a.threads) > 1:
                for t in a.threads:
                    baseline, candidate = (statistics.median(scores[v, pl, t, metric])
                                           for v in ("base", "qrox"))
                    gain = baseline/candidate if metric == "t" else candidate/baseline
                    print(f"B={pl} {unit} @{t} base {baseline:.2f}, qrox {candidate:.2f}, {gain:.3f}x")
            best = min if metric == "t" else max
            base, fast = [best((statistics.median(scores[v, pl, t, metric]), t)
                               for t in a.threads) for v in ("base", "qrox")]
            ratio = base[0]/fast[0] if metric == "t" else fast[0]/base[0]
            print(f"B={pl} {unit}: base {base[0]:.2f} @{base[1]}, "
                  f"qrox {fast[0]:.2f} @{fast[1]}, {ratio:.3f}x")


if __name__ == "__main__":
    main()
