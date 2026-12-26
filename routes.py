"""Extract or inspect a 39-layer Qwen4 synthetic ledger routing fixture."""
import argparse
from collections import Counter
from pathlib import Path
import re


def extract(log):
    records = re.findall(rb"QROX_CAPTURE ([0-9a-f]{8192})\r?$", log, re.MULTILINE)
    return bytes.fromhex(b"".join(records).decode("ascii"))


def validate(data):
    if len(data) != 39*512*8:
        raise ValueError("Expected exactly 39 layers of 512 tokens")
    if any(len(set(data[i:i+8])) != 8 for i in range(0, len(data), 8)):
        raise ValueError("Duplicate expert within one token")


def counts(data, layers, tokens):
    return [hits for layer in layers
            for hits in Counter(data[4096*layer:4096*layer+8*tokens]).values()]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("--from-log", type=Path, help="Create a fixture from QROX_ROUTES=capture")
    args = parser.parse_args()
    raw = extract(args.from_log.read_bytes()) if args.from_log else args.fixture.read_bytes()
    validate(raw)
    if args.from_log:
        with args.fixture.open("xb") as f:
            f.write(raw)
    for selected in (range(39), range(1, 39, 3)):
        for b in (128, 512):
            hits = counts(raw, selected, b)
            print(f"layers={len(selected)} B={b} max={max(hits)}",
                  *(f"at_least_{t}={sum(v for v in hits if v >= t)/sum(hits):.2%}"
                    for t in (12, 32, 64)))
