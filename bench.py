"""Paired, alternating runs of the same llama-batched-bench workload."""
import argparse
import json
import statistics
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def measure(variant, model, threads):
    binary = ROOT / "build" / variant / "bin" / "llama-batched-bench"
    args = [str(binary), "-m", str(model), "-ngl", "0", "-t", str(threads),
            "-tb", str(threads), "-c", "4096", "-npp", "256", "-ntg", "128",
            "-npl", "1,2,4,8", "--output-format", "jsonl"]
    p = subprocess.run(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    rows = []
    for line in p.stdout.splitlines():
        if '{"n_kv_max"' in line:
            row, _ = json.JSONDecoder().raw_decode(line[line.index('{"n_kv_max"'):])
            rows.append(row)
    if p.returncode or sorted(r["pl"] for r in rows) != [1, 2, 4, 8]:
        raise RuntimeError(p.stdout[-3000:])
    for row in rows:
        if (row["pp"], row["tg"], row["n_threads"], row["n_gpu_layers"]) != (256, 128, threads, 0):
            raise ValueError(row)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("--threads", type=int, nargs="+", default=[8, 16, 24, 32])
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--out", type=Path, default=Path("build/results.jsonl"))
    a = parser.parse_args()
    if not a.model.is_file() or a.runs < 1 or min(a.threads) < 1:
        parser.error("Check model, runs and threads")
    scores = {}
    with a.out.open("x") as f:
        for t in a.threads:
            for i in range(a.runs):
                for variant in (["base", "qrox"] if i % 2 == 0 else ["qrox", "base"]):
                    print(f"{variant} threads={t} run={i+1}", flush=True)
                    for r in measure(variant, a.model, t):
                        print(json.dumps(dict(r, variant=variant, run=i+1)), file=f, flush=True)
                        scores.setdefault((variant, r["pl"], t), []).append(r["speed_tg"])
    for pl in [1, 2, 4, 8]:
        base, fast = [max((statistics.median(scores[v, pl, t]), t) for t in a.threads)
                      for v in ["base", "qrox"]]
        print(f"B={pl}: base {base[0]:.2f} t/s @{base[1]}, qrox {fast[0]:.2f} t/s @{fast[1]}, "
              f"{fast[0]/base[0]:.3f}x")


if __name__ == "__main__":
    main()
