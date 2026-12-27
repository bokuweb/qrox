"""Price target Q8 passes only, using widths from an actual MTP decode."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess

from workload import kernel_options


def main():
    root = Path(__file__).resolve().parent
    trace = json.loads((root / "profiles/m1-qwen4/verify-rows.jsonl").read_text().splitlines()[0])
    widths = {int(k): v for k, v in trace["target_width_counts"].items()}
    calls = trace["output_tokens"] - 1
    if sum(widths.values()) + trace["accepted_tokens"] != calls:
        raise ValueError("Incomplete decode trace")
    args = argparse.Namespace(pack_copy=False, pack_mtp=False, dense_spec=False)
    times = {}
    for mode in ("epyc4", "draft4", "gather4", "gather4", "draft4"):
        env = {k: v for k, v in os.environ.items() if not k.startswith("QROX_")}
        env.update(kernel_options(args, mode), QROX_STREAM="1", QROX_STREAM_TRACE="1",
                   QROX_VERIFY_WIDTHS="1")
        if mode == "draft4":
            env["QROX_STREAM_BODY"] = "1"
        elif mode == "epyc4":
            env["QROX_SOLO"] = "1"
        out = subprocess.check_output(["build/dense", "2", "11"], env=env, cwd=root, text=True)
        for line in out.splitlines():
            match = re.fullmatch(r"Stream B=(\d+) matrices=413 bytes=2401189888 .* packed_ms=([\d.]+) .*", line)
            if match:
                print(mode, line, flush=True)
                times.setdefault((mode, int(match[1])), []).append(float(match[2]))
    times = {k: sum(v)/len(v) for k, v in times.items()}
    ordinary = times["epyc4", 1] * calls
    verify = sum(times["draft4", b] * count for b, count in widths.items())
    gathered = sum(times["gather4", b] * count for b, count in widths.items())
    print(f"GATHER_RESULT q8_only draft_ms={verify:.2f} gather_ms={gathered:.2f} "
          f"vs_draft={verify/gathered:.3f}x vs_ordinary={ordinary/gathered:.3f}x", flush=True)
    # Compare the output projection in isolation with draft4's fused
    # verification rows on the reference side, alternating order every pass.
    output_env = dict(env, QROX_STREAM_LOGITS="1", QROX_SKIP_LOGITS="0")
    del output_env["QROX_STREAM_BODY"]
    out = subprocess.check_output(["build/dense", "2", "30"], env=output_env, cwd=root, text=True)
    layers = {}
    for line in out.splitlines():
        match = re.fullmatch(r"Stream B=(\d+) matrices=1 bytes=540344320 .* base_ms=([\d.]+) packed_ms=([\d.]+) .*", line)
        if match:
            print("logits", line, flush=True)
            layers[int(match[1])] = tuple(map(float, match.groups()[1:]))
    before, after = (sum(layers[b][i]*count for b, count in widths.items()) for i in range(2))
    print(f"LOGITS_RESULT native_ms={before:.2f} packed_ms={after:.2f} ratio={before/after:.3f}x")
    rows = []
    env["QROX_SOLO"] = "1"
    for native in (False, True, True, False):
        env.pop("QROX_NATIVE_ROWS", None)
        if native:
            env["QROX_NATIVE_ROWS"] = "1"
        out = subprocess.check_output(["build/dense", "2", "11"], env=env, cwd=root, text=True)
        line, = (s for s in out.splitlines() if s.startswith("Stream B=1 matrices=413 "))
        print("native", int(native), line, flush=True)
        rows.append(float(re.search(r"packed_ms=([0-9.]+)", line)[1]))
    old, new = (rows[0]+rows[3])/2, (rows[1]+rows[2])/2
    print(f"OUTPUT_RESULT normal={old:.3f} native={new:.3f} speedup={old/new:.3f}x")
    print(f"DRAFT_RESULT q8_only calls={calls}->{sum(widths.values())} ordinary_ms={ordinary:.2f} "
          f"verify_ms={verify:.2f} saved_ms={ordinary-verify:.2f} ratio={ordinary/verify:.3f}x")


if __name__ == "__main__":
    main()
