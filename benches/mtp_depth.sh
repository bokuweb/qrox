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
case ${QROX_COMPARE_TAIL_PAUSE:-0},${QROX_COMPARE_PREFIX_PCT:-0},${QROX_COMPARE_HEAD_COLUMNS:-0},${QROX_COMPARE_KEEP_PCT:-0} in
    0,0,0,0) ;;
    0,0,0,[1-5])
        expected=8
        export QROX_MTP_DRAFT=0,5,5,5,5,5,5,5,5
        export QROX_MTP_FIRST_PCT=0,40,40,40,40,40,40,40,40
        export QROX_MTP_PREFIX_PCT=0,80,80,80,80,80,80,80,80
        if [[ $QROX_COMPARE_KEEP_PCT == 1 ]]; then
            export QROX_MTP_KEEP_PCT=0,80,40,40,80,40,80,80,40
        elif [[ $QROX_COMPARE_KEEP_PCT == [345] ]]; then
            # Fixed one-token draft vs confidence-limited drafts, same expert layout.
            export QROX_MTP_SPLIT=1 QROX_MTP_GROUP_SPLIT=4
            if [[ $QROX_COMPARE_KEEP_PCT == 3 ]]; then
                export QROX_MTP_DRAFT=0,1,5,5,1,5,1,1,5
                export QROX_MTP_FIRST_PCT=0,0,40,40,0,40,0,0,40
            elif [[ $QROX_COMPARE_KEEP_PCT == 5 ]]; then
                # Hold depth and tail thresholds constant. Only gate the first guess.
                export QROX_MTP_DRAFT=0,2,2,2,2,2,2,2,2
                export QROX_MTP_FIRST_PCT=0,0,40,40,0,40,0,0,40
            else
                export QROX_MTP_DRAFT=0,1,2,2,1,2,1,1,2
                export QROX_MTP_FIRST_PCT=0
            fi
            export QROX_MTP_PREFIX_PCT=0,0,95,95,0,95,0,0,95
            export QROX_MTP_KEEP_PCT=0,0,80,80,0,80,0,0,80
            if [[ $QROX_COMPARE_KEEP_PCT == 5 ]]; then
                export QROX_MTP_PREFIX_PCT=0,95,95,95,95,95,95,95,95
                export QROX_MTP_KEEP_PCT=0,80,80,80,80,80,80,80,80
            fi
        else
            export QROX_MTP_PREFIX_PCT=0,80,95,95,80,95,80,80,95
            export QROX_MTP_KEEP_PCT=0,80,80,80,80,80,80,80,80
        fi
        ;;
    0,0,1,0)
        expected=8
        export QROX_MTP_DRAFT=0,5,5,5,5,5,5,5,5
        export QROX_MTP_FIRST_PCT=0,40,40,40,40,40,40,40,40
        export QROX_MTP_PREFIX_PCT=0,80,80,80,80,80,80,80,80
        export QROX_MTP_REJECT_HEAD=0 QROX_DRAFT_HEAD_COLUMNS=0,0,1,1,0,1,0,0,1
        ;;
    0,1,0,0)
        expected=8
        export QROX_MTP_DRAFT=0,5,5,5,5,5,5,5,5
        export QROX_MTP_FIRST_PCT=0,40,40,40,40,40,40,40,40
        export QROX_MTP_PREFIX_PCT=0,80,60,70,90,90,70,60,80
        ;;
    1,0,0,0)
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
awk -v expected="$expected" -v count="$QROX_PREDICT" -v check="${QROX_COMPARE_KEEP_PCT:-0}" '
BEGIN {
    split(ENVIRON["QROX_MTP_FIRST_PCT"], first, ",")
    split(ENVIRON["QROX_MTP_KEEP_PCT"], keep, ",")
    split(ENVIRON["QROX_MTP_PREFIX_PCT"], prefix, ",")
}
check && /^mtp_keep_pct=/ { if ($0 != "mtp_keep_pct=" keep[++kc]) bad = 1 }
check && /^mtp_prefix_pct=/ { if ($0 != "mtp_prefix_pct=" prefix[++pc]) bad = 1 }
/^seq=0 ids=/ {
    if (++n == 1) ref = $0
    if ($0 != ref || split($0, ids, ",") != count) bad = 1
}
check == 5 && /^mtp_first_pct=/ { if ($0 != "mtp_first_pct=" first[++fc]) bad = 1 }
check == 5 && /^mtp_first_score=/ {
    split($1, score, "=")
    split($2, bypass, "=")
    split($3, hit, "=")
    if (score[2] < 0 || score[2] > 1 || bypass[2] !~ /^[01]$/ || hit[2] !~ /^[01]$/) bad = 1
    if (bypass[2]) { skipped++; missed += hit[2] }
    else { verified++; hits += hit[2] }
}
check == 5 && /^mtp_first_bypassed=/ {
    split($1, b, "=")
    if (skipped != b[2]+0) bad = 1
    bypass_reports++
}
check == 5 && /^mtp_calls=/ {
    split($1, c, "=")
    split($2, a, /[=\[,]/)
    if (verified + skipped != c[2]+0 || hits != a[3]+0) bad = 1
    printf "first_pct=%d verified=%d hits=%d bypassed=%d bypass_hits=%d\n", first[fc], verified, hits, skipped, missed
    score_reports++
    verified = skipped = hits = missed = 0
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
END {
    if (check == 5 && (fc != 9 || score_reports != expected || bypass_reports != expected)) exit 1
    if (n != 9 || runs != 9 || reports != expected || (check && (kc != 9 || pc != 9)) || bad) exit 1
}
' "$log" || { echo "incomplete profile or greedy ID mismatch" >&2; exit 1; }
grep -E '^(mtp_first_pct=|mtp_prefix_pct=|mtp_keep_pct=|mtp_draft=|usage=decode |mtp_tail_skips=|mtp_tail_pruned=|mtp_calls=|mtp_depth=|mtp_outcome=|mtp_committed=|mtp_bypass_proposal_ms=|threads=)' "$log"
