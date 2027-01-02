#!/usr/bin/env bash
set -euo pipefail
model=${1:?first GGUF shard}
prompt=${2:?prompt token IDs}
gold=${3:?reference greedy token IDs}
log=$(mktemp)
trap 'rm -f "$log"' EXIT
export QROX_PREDICT="$(awk '{n+=NF} END{print n+0}' "$gold")"
expected=$(xargs < "$gold")
[[ -n "$expected" ]]
export QROX_THREADS=${QROX_THREADS:-4} QROX_MMAP_Q8=1 QROX_MTP="$model" QROX_MTP_COARSE=2
export QROX_MTP_COARSE_ROWS=32768 QROX_MTP_DRAFT=5 QROX_MTP_DRAFT_RUN=1
export QROX_MTP_LIVE_RUN=1
export QROX_PROFILE_MTP_EXPERTS=1 QROX_DRAFT_TRACE=1 QROX_MTP_SPLIT=1
export QROX_MTP_GROUP_SPLIT=4 QROX_MTP_END=1 QROX_QSA_FLASH_INPUTS=1
export QROX_MTP_REJECT_HEAD=1 QROX_MTP_PROBE_HEAD=0 QROX_MTP_COMPACT_REJECT=0
export QROX_PROFILE_REJECT=1
export QROX_Q8_EVEN=1
for policy in '0 0' '95 80'; do
    read -r QROX_MTP_PREFIX_PCT QROX_MTP_KEEP_PCT <<< "$policy"
    export QROX_MTP_PREFIX_PCT QROX_MTP_KEEP_PCT
    echo "prefix/keep $policy"
    "${QROX_BIN:-target/release/qrox}" "$model" --generate "$prompt" > "$log" 2>&1 || {
        tail -20 "$log" >&2
        exit 1
    }
    actual=$(sed -n 's/^seq=0 ids=\[\(.*\)\]$/\1/p' "$log" | tr ',' ' ' | xargs)
    [[ "$actual" == "$expected" ]] || { echo "greedy ID mismatch" >&2; exit 1; }
    grep -q '^reject_profile ' "$log" || { echo "missing profile" >&2; exit 1; }
    grep -E '^(reject_profile |mtp_calls=|mtp_expert_split=|lookup )' "$log"
done
