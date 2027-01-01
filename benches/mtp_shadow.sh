#!/usr/bin/env bash
# One fixed greedy sequence, verified before anonymous aggregate reporting.
set -euo pipefail
umask 077
model=${1:?first GGUF shard}
prompt=${2:?prompt IDs}
export QROX_EXPECT_IDS=${3:?reference output IDs}
export QROX_PREDICT=$(awk '{n+=NF} END {print n+0}' "$QROX_EXPECT_IDS")
((QROX_PREDICT >= 2))
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
rustc --edition 2021 benches/mtp_shadow.rs -o "$work/stats"
export QROX_THREADS=${QROX_THREADS:-4} QROX_QSA_FLASH_INPUTS=1 QROX_MMAP_Q8=1
export QROX_MTP="$model" QROX_MTP_COARSE=2 QROX_MTP_COARSE_ROWS=${QROX_MTP_COARSE_ROWS:-32768}
export QROX_MTP_DRAFT=2 QROX_MTP_PREFIX_PCT=95 QROX_MTP_KEEP_PCT=80
export QROX_MTP_SPLIT=1 QROX_MTP_GROUP_SPLIT=4 QROX_MTP_END=1
export QROX_MTP_REJECT_HEAD=0 QROX_MTP_SHADOW=1
"${CARGO_TARGET_DIR:-target}/release/qrox" "$model" --generate "$prompt" >"$work/run"
bash benches/check_greedy.sh "$work/run"
grep -E '^(mtp_calls=|usage=decode)' "$work/run"
test "$(grep -c '^mtp_shadow=' "$work/run")" -eq "$((QROX_PREDICT-1))"
"$work/stats" <"$work/run"
