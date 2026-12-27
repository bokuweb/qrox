"""Compare packed Q8_0 decode kernels on the same VNNI host, in ABBA order."""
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
    parser = argparse.ArgumentParser()
    parser.add_argument("--stripe", action="store_true")
    stripe = parser.parse_args().stripe
    options = argparse.Namespace(pack_copy=False, pack_mtp=False, dense_spec=False)
    env = {k: v for k, v in os.environ.items() if not k.startswith("QROX_")}
    env.update(kernel_options(options, "epyc4"), QROX_STREAM="1", QROX_SOLO="1")
    modes = (0, 2, 4, 4, 2, 0) if stripe else (0, 1, 1, 0)
    key = "QROX_Q8_STRIPE" if stripe else "QROX_Q8_DECODE_ASM"
    times = {m: [] for m in modes}
    with tempfile.TemporaryDirectory() as tmp:
        ref = Path(tmp) / "0"
        for i, mode in enumerate(modes):
            path = Path(tmp) / str(i)
            env.update({key: str(mode), "QROX_SOLO_DUMP": str(path)})
            out = subprocess.check_output(["build/dense", "2", "12"], env=env,
                                          cwd=Path(__file__).resolve().parent, text=True)
            line, = (s for s in out.splitlines() if s.startswith("Stream B=1 matrices=413 "))
            print(key, mode, line, flush=True)
            if not path.stat().st_size or not filecmp.cmp(ref, path, shallow=False):
                raise RuntimeError("Packed Q8 output mismatch")
            times[mode].append(float(re.search(r"packed_ms=([0-9.]+)", line)[1]))
        if stripe:
            a = statistics.mean(times[0])
            for m in (2,4):
                b = statistics.mean(times[m])
                print(f"STRIPE_RESULT tiles={m} bytes_equal={ref.stat().st_size} base_ms={a:.3f} stripe_ms={b:.3f} speedup={a/b:.4f}x")
            return
        a, b = map(statistics.mean, times.values())
        print(f"ASM_RESULT bytes_equal={ref.stat().st_size} base_ms={a:.3f} asm_ms={b:.3f} speedup={a/b:.4f}x")


if __name__ == "__main__":
    main()
