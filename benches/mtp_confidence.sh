#!/usr/bin/env bash
# Hold the verifier fixed while varying when to score and retain proposal two.
set -euo pipefail
model=${1:?first Qwen4 GGUF shard}
prompt=${2:?prompt token IDs}
threads=${QROX_THREADS:-32}
export QROX_PREDICT=${QROX_PREDICT:-256}
[[ $threads =~ ^[1-9][0-9]*$ && $QROX_PREDICT =~ ^[1-9][0-9]*$ ]] || exit 2
umask 077
log=$(mktemp)
trap 'rm -f "$log"' EXIT
export QROX_THREADS=$threads,$threads,$threads,$threads,$threads,$threads,$threads,$threads,$threads
export QROX_MMAP_Q8=1 QROX_MTP="$model" QROX_MTP_COARSE=2
export QROX_MTP_DRAFT=0,2,2,2,2,2,2,2,2 QROX_MTP_FIRST_PCT=0
export QROX_DRAFT_TRACE=1
export QROX_MTP_SPLIT=1 QROX_MTP_GROUP_SPLIT=4 QROX_MTP_END=1
export QROX_PROFILE_GDN_PAIR=1 QROX_PROFILE_MTP_EXPERTS=1
case ${QROX_STRICT_CONFIDENCE:-0}:${QROX_REVERSE_CONFIDENCE:-0} in
    0:0) prefix=95,90,85,80,80,85,90,95; keep=80,70,60,50,50,60,70,80 ;;
    0:1) prefix=80,85,90,95,95,90,85,80; keep=50,60,70,80,80,70,60,50 ;;
    1:0) prefix=95,99,99,95,95,99,99,95; keep=80,95,90,90,90,90,95,80 ;;
    1:1) prefix=95,99,99,95,95,99,99,95; keep=90,90,95,80,80,95,90,90 ;;
    *) echo "confidence switches must be 0 or 1" >&2; exit 2 ;;
esac
export QROX_MTP_PREFIX_PCT=0,$prefix QROX_MTP_KEEP_PCT=0,$keep
export QROX_MTP_REJECT_HEAD=0
export QROX_LIVE_MIX=1 QROX_LIVE_COLUMNS=1 QROX_LIVE_GDN=1 QROX_LIVE_QSA=1
export QROX_LIVE_ROUTER=1 QROX_LIVE_PLE=1 QROX_BORROW_PAIR=1 QROX_FUSE_GATE2=1 QROX_GDN_PREFIX=1
"${QROX_BIN:-target/release/qrox}" "$model" --generate "$prompt" >"$log"
bash "$(dirname "$0")/check_greedy.sh" "$log"
awk -v count="$QROX_PREDICT" '
BEGIN {
    split(ENVIRON["QROX_MTP_PREFIX_PCT"], p, ",")
    split(ENVIRON["QROX_MTP_KEEP_PCT"], k, ",")
}
/^mtp_draft=/ { run++; if ($1 != "mtp_draft=" (run == 1 ? 0 : 2)) bad=1 }
/^mtp_prefix_pct=/ { if ($1 != "mtp_prefix_pct=" p[run]) bad=1; np++ }
/^mtp_keep_pct=/ { if ($1 != "mtp_keep_pct=" k[run]) bad=1; nk++ }
/^mtp_calls=[1-9]/ {
    calls++
    split($1, expected, "=")
    batches=committed=0
}
/^mtp_depth=/ {
    if ($1 !~ /^mtp_depth=[12]$/ || $2 !~ /^calls=[1-9]/ || $5 !~ /^committed=[1-9]/) bad=1
    split($2, n, "=")
    split($5, m, "=")
    batches+=n[2]
    committed+=m[2]
}
/^mtp_committed=/ {
    if (batches != expected[2] || $1 != "mtp_committed=" committed || !committed) bad=1
    totals++
}
/^threads=/ { if ($3 !~ /^prompt=/ || $4 != "predicted=" count) bad=1; timing++ }
/^seq=0 ids=/ {
    if (!ids) {
        ref=$0
        if (split(ref, tokens, ",") != count) bad=1
    }
    if ($0 != ref) bad=1
    ids++
}
END {
    if (bad || run != 9 || np != 9 || nk != 9 || calls != 8 || totals != 8 || timing != 9 || ids != 9) exit 1
    print "greedy_ids_matched=" count " rounds=" ids
}' "$log"
grep -E '^(mtp_prefix_pct=|mtp_keep_pct=|mtp_tail_pruned=|mtp_calls=|mtp_depth=|mtp_outcome=|mtp_committed=|threads=)' "$log"
