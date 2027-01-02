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
# A padded width of six can hide different live widths for the same outcome.
sed '1s/routes=3/routes=4/;5s/routes=3/routes=5/;5s/kept=3/kept=2/;6s/keep=3/keep=2/' "$log" |
    awk -v by_width=1 -f mtp_outcomes.awk | awk '
    $1=="round=1" && $2=="outcome=first" && $11=="live=4" && $12=="discarded_positions=3" { a++ }
    $1=="round=1" && $2=="outcome=later" && $11=="live=5" && $12=="discarded_positions=3" { b++ }
    $1=="round=1" && $2=="outcome=later" && $11=="live=3" && $12=="discarded_positions=1" { d++ }
    $1=="round=2" && $2=="outcome=full" && $11=="live=3" && $12=="discarded_positions=0" { c++ }
    END { if (NR!=6 || a!=1 || b!=1 || c!=1 || d!=1) exit 1 }
'
if sed '14d' "$log" | awk -v by_width=1 -f mtp_outcomes.awk >/dev/null 2>&1; then
    echo "accepted incomplete width profile" >&2
    exit 1
fi
