#!/usr/bin/env bash
set -euo pipefail
log=${1:?generation log}
# Optional whitespace-delimited greedy output IDs from a standard CPU run.
# Check the warmup against that independent reference before comparing rounds.
if [[ -n ${QROX_EXPECT_IDS:-} ]]; then
    awk -v count="$QROX_PREDICT" '
        FILENAME == ARGV[1] {
            for (i=1; i<=NF; i++) {
                if ($i !~ /^[0-9]+$/) exit 1
                ref[++n]=$i
            }
            next
        }
        /^seq=0 ids=/ && !seen {
            seen=1
            sub(/^seq=0 ids=\[/, "")
            sub(/\]$/, "")
            if (split($0, ids, /, */) != count || n != count) exit 1
            for (i=1; i<=count; i++) if (ids[i] != ref[i]) {
                print "baseline mismatch at token " i > "/dev/stderr"
                exit 1
            }
        }
        END { if (!seen) exit 1 }
    ' "$QROX_EXPECT_IDS" "$log" || { echo "external greedy ID check failed" >&2; exit 1; }
    echo "baseline_ids_matched=$QROX_PREDICT"
fi
