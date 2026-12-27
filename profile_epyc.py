"""Measure Q8_0 matrices using the workload.py EPYC preset on a VNNI host."""
import argparse
import os
import subprocess
from pathlib import Path

from workload import kernel_options


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--runs", type=int, default=12)
    args = parser.parse_args()
    if args.threads < 1 or args.runs < 4:
        parser.error("Use positive threads and at least four runs")
    options = argparse.Namespace(pack_copy=False, pack_mtp=False, dense_spec=False)
    env = {k: v for k, v in os.environ.items() if not k.startswith("QROX_")}
    env.update(kernel_options(options, "epyc4"), QROX_STREAM="1")
    for extra in ({}, {"QROX_STREAM_512": "1"}):
        subprocess.run(["build/dense", str(args.threads), str(args.runs)],
                       cwd=Path(__file__).resolve().parent, env={**env, **extra}, check=True)


if __name__ == "__main__":
    main()
