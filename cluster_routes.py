"""Estimate worker-local Expert visits and load for a six-request routing trace."""
from collections import Counter
from pathlib import Path
import argparse


def partition(record, rows, workers):
    if len(record) != 48 or any(len(set(record[i:i+8])) != 8 for i in range(0,48,8)):
        raise ValueError("Expected six sets of eight distinct Expert IDs")
    if rows not in (512, 1024, 2048) or not 1 <= workers <= 32:
        raise ValueError("Unsupported row or worker count")
    units = rows // 16
    costs = [n+1 for _, n in sorted(Counter(record).items())]
    total = sum(costs)*units
    cuts = [total*i//workers for i in range(workers+1)]
    loads = [0]*workers
    visits = 0
    base = 0
    for rate in costs:
        bounds = [min(units, max(0, (pos-base+rate//2)//rate)) for pos in cuts]
        for i, (lo, hi) in enumerate(zip(bounds, bounds[1:])):
            visits += hi > lo
            loads[i] += rate*(hi-lo)
        base += rate*units
    assert sum(loads) == total
    return len(costs)*workers, visits, max(loads)*workers/total


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("routes", type=Path)
    data = parser.parse_args().routes.read_bytes()
    if not data or len(data)%48:
        parser.error("Expected complete 48-byte records")
    print("workers rows records original_visits clustered_visits mean_peak_over_ideal worst_peak_over_ideal")
    for workers in (2,32):
        for rows in (512,1024,2048):
            old, new, peak = zip(*(partition(data[i:i+48], rows, workers) for i in range(0,len(data),48)))
            print(workers, rows, len(peak), sum(old), sum(new), round(sum(peak)/len(peak),4), round(max(peak),4))
