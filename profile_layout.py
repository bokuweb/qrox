"""Compare Q8 layouts and decode instruction schedules on the same EPYC."""
import argparse
import filecmp
import os
from pathlib import Path
import re
import statistics
import subprocess
import tempfile

from workload import kernel_options


def main():
    options = argparse.Namespace(pack_copy=False, pack_mtp=False, dense_spec=False)
    env = {k: v for k, v in os.environ.items() if not k.startswith("QROX_")}
    env.update(kernel_options(options, "epyc4"), QROX_STREAM="1", QROX_DECODE_ONLY="1")
    variants = [(0, 0), (1, 0), (1, 1), (0, 1)]
    times = {(v, b): [] for v in variants for b in (1, 6)}
    with tempfile.TemporaryDirectory() as tmp:
        ref = Path(tmp) / "0"
        for i, v in enumerate(variants + variants[::-1]):
            path = Path(tmp) / str(i)
            env.update(QROX_Q8_PAIR=str(v[0]), QROX_Q8_DECODE_ASM=str(v[1]),
                       QROX_STREAM_DUMP=str(path))
            out = subprocess.check_output(["build/dense", "2", "12"], env=env,
                                          cwd=Path(__file__).resolve().parent, text=True)
            if path.stat().st_size != 6401792 * 7 or not filecmp.cmp(ref, path, shallow=False):
                raise RuntimeError(f"Packed Q8 output mismatch for {v}")
            for b in (1, 6):
                line, = (s for s in out.splitlines() if s.startswith(f"Stream B={b} matrices=413 "))
                print(f"pair={v[0]} asm={v[1]}", line, flush=True)
                times[v, b].append(float(re.search(r"packed_ms=([0-9.]+)", line)[1]))
            if i:
                path.unlink()
        for v in variants:
            for b in (1, 6):
                before = statistics.mean(times[variants[0], b])
                after = statistics.mean(times[v, b])
                print(f"LAYOUT pair={v[0]} asm={v[1]} B={b} ms={after:.3f} speedup={before/after:.4f}x")
        print(f"bytes_equal={ref.stat().st_size}")


if __name__ == "__main__":
    main()
