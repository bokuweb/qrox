#!/usr/bin/env bash
# Compare max-2, max-5, relaxed max-5, and the same relaxed policy with gating.
set -euo pipefail
model=${1:?first GGUF shard}
prompt=${2:?prompt ID file}
export QROX_EXPECT_IDS=${3:?standard greedy ID file}
export QROX_PREDICT=$(awk '{ n+=NF } END {print n+0}' "$QROX_EXPECT_IDS")
threads=${QROX_THREADS:-4}
[[ $threads =~ ^[1-9][0-9]*$ ]]
export QROX_THREADS=$threads,$threads,$threads,$threads,$threads
export QROX_QSA_FLASH_INPUTS=1 QROX_Q8_EVEN=1 QROX_Q8_TASKS=${QROX_Q8_TASKS:-8}
export QROX_DRAFT_HEAD_COLUMNS=1 QROX_MMAP_Q8=1 QROX_MTP="$model" QROX_MTP_COARSE=2
export QROX_MTP_DRAFT=2,2,5,5,5 QROX_MTP_PREFIX_PCT=95,95,95,75,75
export QROX_MTP_KEEP_PCT=80,80,80,55,55 QROX_MTP_DEEP_KEEP_PCT=0,0,0,75,75
export QROX_MTP_CHAIN_GATE=0,0,0,0,1 QROX_MTP_SPLIT=1 QROX_MTP_GROUP_SPLIT=4
export QROX_MTP_END=1 QROX_PROFILE_GDN_PAIR=1 QROX_PROFILE_MTP_EXPERTS=1 QROX_MTP_REJECT_HEAD=0
export QROX_MTP_COARSE_ROWS=32768 QROX_MTP_LIVE_RUN=1
export QROX_DRAFT_TRACE=1
log=$(mktemp)
trap 'rm -f "$log"' EXIT
"${QROX_BIN:-target/release/qrox}" "$model" --generate "$prompt" >"$log"
awk '
/^mtp_live_run=true$/ { live++ }
/^seq=0 ids=/ {
    if (++n == 1) ref=$0
    if ($0 != ref) bad=1
}
/^mtp_chain_gate=true$/ { enabled++; at=n+1 }
/^(threads=|decode_live=|mtp_skipped_inputs=|mtp_depth=|mtp_expert_traffic_calls=)/ { print }
END {
    if (live != 1 || n != 5 || enabled != 1 || at != 5 || bad) {
        print "missing live schedule or rounds, unexpected gate setting or divergent token IDs" > "/dev/stderr"
        exit 1
    }
}' "$log"
bash benches/check_greedy.sh "$log"
