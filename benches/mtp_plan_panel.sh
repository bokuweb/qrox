#!/usr/bin/env bash
# Two warmups (BA), then ABBA. A = lookup first, B = anchored plan before MTP.
set -euo pipefail
umask 077
model=${1:?first GGUF shard}
prompt=${2:?prompt IDs}
export QROX_EXPECT_IDS=${3:?llama.cpp greedy output IDs}
export QROX_PREDICT=$(awk '{n+=NF} END {print n+0}' "$QROX_EXPECT_IDS")
threads=${QROX_THREADS:-6}
[[ $threads =~ ^[1-9][0-9]*$ ]]
export QROX_THREADS=$threads,$threads,$threads,$threads,$threads,$threads
export QROX_QSA_FLASH_INPUTS=1 QROX_Q8_EVEN=1 QROX_Q8_TASKS=${QROX_Q8_TASKS:-8}
export QROX_DRAFT_HEAD_COLUMNS=1 QROX_MMAP_Q8=1 QROX_MTP="$model" QROX_MTP_COARSE=2
export QROX_MTP_SPLIT=1 QROX_MTP_GROUP_SPLIT=4 QROX_MTP_COARSE_ROWS=32768
export QROX_MTP_DRAFT=5 QROX_MTP_PREFIX_PCT=75 QROX_MTP_KEEP_PCT=55 QROX_MTP_DEEP_KEEP_PCT=75
export QROX_MTP_FIRST_PCT=40 QROX_MTP_CHAIN_GATE=1 QROX_MTP_CHAIN_PROBE=1
export QROX_MTP_PROBE_PCT=90 QROX_MTP_PROBE_KEEP_PCT=85 QROX_MTP_END=1
export QROX_GDN_INPUT_PAIR=1 QROX_GDN_REUSE_PAIR=1 QROX_MIX_RMS_LANES=0 QROX_GDN_BORROW_Z=1
export QROX_PROFILE_GDN_PAIR=1 QROX_PROFILE_MTP_EXPERTS=1 QROX_MTP_REJECT_HEAD=0
export QROX_MTP_LIVE_RUN=1 QROX_DRAFT_TRACE=1
export QROX_EXAMPLE=0,1,1,0,0,1 QROX_DRAFT_ADAPTIVE=0,1,1,0,0,1 QROX_MTP_PLAN_PANEL=1,0,0,1,1,0
log=$(mktemp)
trap 'rm -f "$log"' EXIT
"${QROX_BIN:-target/release/qrox}" "$model" --generate "$prompt" >"$log"
bash "$(dirname "$0")/check_greedy.sh" "$log"
[[ $(grep -c '^seq=0 ids=' "$log") -eq 6 ]]
[[ $(grep '^seq=0 ids=' "$log" | sort -u | wc -l) -eq 1 ]]
[[ $(grep -c '^mtp_plan_panel_batches=' "$log") -eq 3 ]]
grep -E '^(mtp_plan_panel_batches=|mtp_calls=|lookup |threads=)' "$log"
