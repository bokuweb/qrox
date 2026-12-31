"""Extract five-, six- or eight-position Expert routes from synthetic Qwen4 requests."""
import argparse
from collections import Counter
from pathlib import Path
import re


def extract(lines, width=6):
    tag = {5: b"QROX_FIVE", 6: b"QROX_SIX", 8: b"QROX_EIGHT"}[width]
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
    if width not in (5, 6, 8):
        raise ValueError("Expected five, six or eight rows")
    stride = 8*width
    if not raw or len(raw) % stride:
        raise ValueError("Incomplete projection")
    if any(len(set(raw[i:i+8])) != 8 for i in range(0, len(raw), 8)):
        raise ValueError("Duplicate Expert within one token")
    histogram = Counter()
    for i in range(0, len(raw), stride):
        histogram.update(Counter(raw[i:i+stride]).values())
    return histogram, [sum(((n+w-1)//w)*freq for n, freq in histogram.items()) for w in (4, 6)]


def verification_bytes(raw, expert):
    """Logical GGUF expert traffic for 40-layer, five-position target calls."""
    if len(expert) != 40 or len(raw) % (40*40):
        raise ValueError("Expected complete Qwen4 verification steps")
    passes(raw, 5)
    old = shared = 0
    for i in range(0, len(raw), 40):
        weights = expert[(i//40) % 40]
        counts = Counter(raw[i:i+40])
        shared += len(counts)*weights
        old += (len(counts) + sum(n == 5 for n in counts.values()))*weights
    return old, shared


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("log", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--width", type=int, choices=(5,6,8), default=6)
    p.add_argument("--shards", nargs="+", type=Path, help="Estimate logical Expert bytes at width 5")
    args = p.parse_args()
    if args.shards and args.width != 5:
        p.error("--shards requires --width 5")
    with args.log.open("rb") as log:
        data = extract(log, args.width)
    hist, (four, six) = passes(data, args.width)
    print("projections", len(data)//(8*args.width), "hits", sorted(hist.items()))
    if args.width == 8:
        pairs = sum((n//2)*freq for n, freq in hist.items())
        print("paired_slots", 2*pairs, "total_slots", len(data),
              "width2", len(data)-pairs, "width4", four, "width8", sum(hist.values()))
    else:
        print("width4", four, "width6", six, "saved", f"{1-six/four:.2%}")
    if args.shards:
        from decode_routes import sizes
        old, shared = verification_bytes(data, sizes(args.shards)[1])
        print("logical_expert_bytes", old, shared, "saved", f"{1-shared/old:.2%}")
    args.out.write_bytes(data)
