#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
log=$(mktemp)
trap 'rm -f "$log"' EXIT
for round in 1 2; do
    for keep in 1 2 3; do
        echo "mtp_routes=3 kept=$keep discarded_bytes=$((3-keep))"
        echo "draft_keep=$keep width=6 proposal_ms=1 target_ms=2 logits_ms=3 recovery_ms=0.1 batch_ms=6.1"
    done
    echo 'mtp_expert_traffic_calls=3 discarded_bytes=3'
done >"$log"
awk -f mtp_outcomes.awk "$log" | awk '
    $2=="outcome=first" && $4=="committed=1" && $10=="discarded_bytes=2" { a++ }
    $2=="outcome=later" && $4=="committed=2" && $8=="recovery_ms=0.100" { b++ }
    $2=="outcome=full" && $4=="committed=3" && $6=="target_ms=2.000" { c++ }
    END { if (NR!=6 || a!=2 || b!=2 || c!=2) exit 1 }
'
for edit in '2d' '1d' '2s/keep=1/keep=2/' '7s/bytes=3/bytes=4/' '2s/target_ms/missing/' '14d'; do
    if sed "$edit" "$log" | awk -f mtp_outcomes.awk >/dev/null 2>&1; then
        echo "accepted corrupt trace $edit" >&2
        exit 1
    fi
done
