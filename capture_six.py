"""Extract 6-row projection calls from a synthetic Qwen4 ledger run."""
import argparse
from collections import Counter
from pathlib import Path
import re


def extract(lines):
    raw = bytearray()
    for line in lines:
        if b"QROX_SIX" not in line:
            continue
        match = re.fullmatch(rb"QROX_SIX ([0-9a-f]{96})", line.rstrip())
        if not match:
            raise ValueError("Malformed six-row route")
        raw.extend(bytes.fromhex(match[1].decode()))
    if not raw:
        raise ValueError("Missing six-row route")
    return bytes(raw)


def passes(raw):
    if not raw or len(raw) % 48:
        raise ValueError("Expected six rows per projection")
    if any(len(set(raw[i:i+8])) != 8 for i in range(0, len(raw), 8)):
        raise ValueError("Duplicate Expert within one token")
    histogram = Counter()
    for i in range(0, len(raw), 48):
        histogram.update(Counter(raw[i:i+48]).values())
    return histogram, [sum(((n+w-1)//w)*freq for n, freq in histogram.items()) for w in (4, 6)]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("log", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    with args.log.open("rb") as log:
        data = extract(log)
    hist, (four, six) = passes(data)
    print("projections", len(data)//48, "hits", sorted(hist.items()))
    print("width4", four, "width6", six, "saved", f"{1-six/four:.2%}")
    args.out.write_bytes(data)
