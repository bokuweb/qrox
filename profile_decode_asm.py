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
    options = argparse.Namespace(pack_copy=False, pack_mtp=False, dense_spec=False)
    env = {k: v for k, v in os.environ.items() if not k.startswith("QROX_")}
    env.update(kernel_options(options, "epyc4"), QROX_STREAM="1", QROX_SOLO="1")
    parser = argparse.ArgumentParser()
    parser.add_argument("--ahead", action="store_true")
    ahead = parser.parse_args().ahead
    modes = (0, 4, 8, 8, 4, 0) if ahead else (0, 1, 1, 0)
    key = "QROX_Q8_DECODE_AHEAD" if ahead else "QROX_Q8_DECODE_ASM"
    times = {mode: [] for mode in modes}
    with tempfile.TemporaryDirectory() as tmp:
        ref = Path(tmp) / "0"
        for i, mode in enumerate(modes):
            path = Path(tmp) / str(i)
            env[key] = str(mode)
            env["QROX_SOLO_DUMP"] = str(path)
            out = subprocess.check_output(["build/dense", "2", "12"], env=env,
                                          cwd=Path(__file__).resolve().parent, text=True)
            line, = (s for s in out.splitlines() if s.startswith("Stream B=1 matrices=413 "))
            print("ahead" if ahead else "asm", mode, line, flush=True)
            if not path.stat().st_size or not filecmp.cmp(ref, path, shallow=False):
                raise RuntimeError("Packed Q8 output mismatch")
            times[mode].append(float(re.search(r"packed_ms=([0-9.]+)", line)[1]))
        a = statistics.mean(times[0])
        for mode in sorted(set(modes) - {0}):
            b = statistics.mean(times[mode])
            label = f"AHEAD_RESULT blocks={mode}" if ahead else "ASM_RESULT"
            metric = "ahead_ms" if ahead else "asm_ms"
            print(f"{label} bytes_equal={ref.stat().st_size} base_ms={a:.3f} {metric}={b:.3f} speedup={a/b:.4f}x")


if __name__ == "__main__":
    main()
