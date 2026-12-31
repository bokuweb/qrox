#!/usr/bin/env bash
# Warm up once, then compare greedy / one / two / confidence-limited five
# and reverse the order in one process. Keep token IDs out of stdout.
set -euo pipefail
model=${1:?first Qwen4 GGUF shard with MTP}
prompt=${2:?prompt token IDs}
threads=${QROX_THREADS:-32}
export QROX_PREDICT=${QROX_PREDICT:-112}
[[ $threads =~ ^[1-9][0-9]*$ && $QROX_PREDICT =~ ^[1-9][0-9]*$ ]] || exit 2
umask 077
log=$(mktemp)
trap 'rm -f "$log"' EXIT
export QROX_THREADS=$threads,$threads,$threads,$threads,$threads,$threads,$threads,$threads,$threads
export QROX_MMAP_Q8=1 QROX_MTP="$model" QROX_MTP_COARSE=2
export QROX_MTP_DRAFT=0,0,1,2,5,5,2,1,0 QROX_DRAFT_TRACE=1 QROX_MTP_END=1
export QROX_MTP_FIRST_PCT=0,0,0,0,40,40,0,0,0 QROX_MTP_PREFIX_PCT=0,0,0,0,80,80,0,0,0
expected=6
case ${QROX_COMPARE_TAIL_PAUSE:-0},${QROX_COMPARE_PREFIX_PCT:-0},${QROX_COMPARE_HEAD_COLUMNS:-0} in
    0,0,0) ;;
    0,0,1)
        expected=8
        export QROX_MTP_DRAFT=0,5,5,5,5,5,5,5,5
        export QROX_MTP_FIRST_PCT=0,40,40,40,40,40,40,40,40
        export QROX_MTP_PREFIX_PCT=0,80,80,80,80,80,80,80,80
        export QROX_MTP_REJECT_HEAD=0 QROX_DRAFT_HEAD_COLUMNS=0,0,1,1,0,1,0,0,1
        ;;
    0,1,0)
        expected=8
        export QROX_MTP_DRAFT=0,5,5,5,5,5,5,5,5
        export QROX_MTP_FIRST_PCT=0,40,40,40,40,40,40,40,40
        export QROX_MTP_PREFIX_PCT=0,80,60,70,90,90,70,60,80
        ;;
    1,0,0)
        expected=8
        export QROX_MTP_DRAFT=0,5,5,5,5,5,5,5,5
        export QROX_MTP_FIRST_PCT=0,40,40,40,40,40,40,40,40
        export QROX_MTP_PREFIX_PCT=0,80,80,80,80,80,80,80,80
        export QROX_MTP_TAIL_PAUSE=0,0,1,1,0,1,0,0,1
        ;;
    *) exit 2 ;;
esac
export QROX_LIVE_MIX=1 QROX_LIVE_COLUMNS=1 QROX_LIVE_GDN=1 QROX_LIVE_QSA=1
export QROX_LIVE_ROUTER=1 QROX_LIVE_PLE=1 QROX_BORROW_PAIR=1 QROX_FUSE_GATE2=1 QROX_GDN_PREFIX=1
"${QROX_BIN:-target/release/qrox}" "$model" --generate "$prompt" >"$log"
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
awk -v expected="$expected" -v count="$QROX_PREDICT" '
/^seq=0 ids=/ {
    if (++n == 1) ref = $0
    if ($0 != ref || split($0, ids, ",") != count) bad = 1
}
/^mtp_depth=/ {
    for (i=2; i<=NF; ++i) {
        split($i, kv, "=")
        if (kv[1] == "committed") committed += kv[2]
        if (kv[1] == "accepted") accepted += kv[2]
    }
}
/^mtp_outcome=/ {
    for (i=2; i<=NF; ++i) {
        split($i, kv, "=")
        if (kv[1] == "accepted") outcomes += kv[2]
    }
}
/^mtp_committed=/ {
    split($1, kv, "=")
    if (committed != kv[2] || accepted != outcomes) bad = 1
    committed = accepted = outcomes = 0
    reports++
}
/^threads=/ { runs++ }
END { if (n != 9 || runs != 9 || reports != expected || bad) exit 1 }
' "$log" || { echo "incomplete profile or greedy ID mismatch" >&2; exit 1; }
grep -E '^(mtp_draft=|usage=decode |mtp_tail_skips=|mtp_tail_pruned=|mtp_calls=|mtp_depth=|mtp_outcome=|mtp_committed=|mtp_bypass_proposal_ms=|threads=)' "$log"
