"""Extract five- or Expert Expert routes from synthetic Qwen4 requests."""
import argparse
from collections import Counter
from pathlib import Path
import re


def extract(lines, width=6):
    tag = {5: b"QROX_FIVE", 6: b"QROX_SIX"}[width]
    pattern = re.compile(tag + rb" ([0-9a-f]{%d})" % (16*width))
    raw = bytearray()
    for line in lines:
        if tag not in line:
            continue
        match = pattern.fullmatch(line.rstrip())
        if not match:
            raise ValueError("Malformed Expert route")
        raw.extend(bytes.fromhex(match[1].decode()))
    if not raw:
        raise ValueError("Missing Expert route")
    return bytes(raw)


def passes(raw, width=6):
    if width not in (5, 6):
        raise ValueError("Expected five or six rows")
    stride = 8*width
    if not raw or len(raw) % stride:
        raise ValueError("Incomplete projection")
    if any(len(set(raw[i:i+8])) != 8 for i in range(0, len(raw), 8)):
        raise ValueError("Duplicate Expert within one token")
    histogram = Counter()
    for i in range(0, len(raw), stride):
        histogram.update(Counter(raw[i:i+stride]).values())
    return histogram, [sum(((n+w-1)//w)*freq for n, freq in histogram.items()) for w in (4, 6)]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("log", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--width", type=int, choices=(5,6), default=6)
    args = p.parse_args()
    with args.log.open("rb") as log:
        data = extract(log, args.width)
    hist, (four, six) = passes(data, args.width)
    print("projections", len(data)//(8*args.width), "hits", sorted(hist.items()))
    print("width4", four, "width6", six, "saved", f"{1-six/four:.2%}")
    args.out.write_bytes(data)
