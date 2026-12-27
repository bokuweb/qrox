"""Summarize expert kernels, excluding the separate MTP layer."""
import csv
import os
import statistics
import sys
from pathlib import Path

counts = {("iq4_xs", 2048): 16, ("q4_K", 2048): 48, ("q5_K", 2048): 16,
          ("q5_K", 512): 32, ("q6_K", 512): 8}
root = Path(sys.argv[1])
samples = {}
checks = {}
within = {}
for variant in ("base", "qrox"):
    files = list(root.glob(variant + ".*.csv"))
    if len(files) != 2:
        raise SystemExit(f"Expected two runs for {variant}")
    for path in files:
        with path.open() as f:
            for row in csv.DictReader(f):
                key = row["type"], int(row["k"]), int(row["b"]), int(row["threads"])
                if within.setdefault((variant,key),row["checksum"]) != row["checksum"]:
                    raise SystemExit(f"Non-deterministic output {variant} {key}")
                exact = checks.setdefault(key, row["checksum"]) == row["checksum"]
                verified = (variant=="qrox" and key[0] in ("iq4_xs","q4_K","q5_K","q6_K") and
                            0 <= float(row.get("verified_max_abs",-1)) <= 0.0001)
                if not exact and not verified:
                    raise SystemExit(f"Output mismatch {key}")
                samples.setdefault((key, variant), []).append(float(row["median_us"]))
shapes = {(t,k,b) for t,k,b,_ in checks}
both = any(t=="q6_K" and k==2048 for t,k,_ in shapes)
if both:
    counts["q6_K",2048]=0
q6_counts = {("q6_K",2048):48, ("q5_K",2048):32, ("q6_K",512):40}
decode = {(t,k,b) for t,k in counts for b in (1,5 if "PROFILE_FIVE" in os.environ else 6)}
prefill = {(t,k,128) for t,k in counts}
legacy = {shape for shape in prefill if shape[0]=="q5_K"}
wide = prefill | {(t,k,512) for t,k in counts}
if (shapes not in (decode, decode|legacy, decode|prefill, wide, decode|wide)
    or len({key[3] for key in checks}) != 1
    or len(samples) != 2*len(checks) or any(len(s) != 2 for s in samples.values())):
    raise SystemExit("Incomplete results")
print("B type K baseline_us qrox_us speedup")
for batch in sorted({key[2] for key in checks}):
    totals = [0., 0.]
    q6 = [0., 0.]
    for key in sorted(checks):
        typ, k, b, _ = key
        if batch != b:
            continue
        a, z = [statistics.mean(samples[key, v]) for v in ("base", "qrox")]
        totals[0] += a * counts[typ, k]
        totals[1] += z * counts[typ, k]
        q6[0] += a*q6_counts.get((typ,k),0)
        q6[1] += z*q6_counts.get((typ,k),0)
        print(b, typ, k, f"{a:.1f} {z:.1f} {a/z:.3f}x")
    print("Q5_K only (ms)" if batch==128 and shapes==decode|legacy else "Weighted sum (ms)", *(round(t/1000, 2) for t in totals),
          f"{totals[0]/totals[1]:.3f}x")
    if both:
        print("UD-Q6_K weighted (ms)", *(round(t/1000,2) for t in q6), f"{q6[0]/q6[1]:.3f}x")
