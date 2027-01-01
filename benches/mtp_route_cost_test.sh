#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
data='mtp_routes=3 first_pct=40 kept=2 row_bytes=100 unique_bytes=210 discarded_bytes=50
mtp_routes=2 first_pct=99 kept=2 row_bytes=100 unique_bytes=150 discarded_bytes=0
mtp_expert_traffic_calls=2 unique_bytes=360 suffix_bytes=160 discarded_bytes=50'
report=$(awk -f mtp_route_cost.awk <<<"$data")
grep -qx 'floor=40 replaced=0 extra_steps=0 bytes=360 vs_serial=0.90000' <<<"$report"
grep -qx 'floor=50 replaced=1 extra_steps=1 bytes=350 vs_serial=0.87500' <<<"$report"
grep -qx 'floor=100 replaced=2 extra_steps=2 bytes=400 vs_serial=1.00000' <<<"$report"
for invalid in "" "${data#*$'\n'}" "${data/kept=2/kept=4}" "${data/bytes=360/bytes=350}" "$data"$'\n'"$data"; do
    if awk -f mtp_route_cost.awk <<<"$invalid" >/dev/null 2>&1; then
        echo 'invalid profile passed' >&2
        exit 1
    fi
done
