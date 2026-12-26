"""Aggregate qrox worker-zero timings including barrier waits."""
from collections import Counter
import fileinput

calls, micros = Counter(), Counter()
for line in fileinput.input():
    if line.startswith("QROX_OP "):
        _, key, n, us = line.split()
        calls[key] += int(n)
        micros[key] += int(us)
total = sum(micros.values())
if not total:
    raise SystemExit("Missing trace data. Run qrox with QROX_TRACE=1.")
print("op calls total_ms avg_us percent")
for key, us in micros.most_common():
    print(key, calls[key], round(us/1000,2), round(us/calls[key],2), round(100*us/total,2))
