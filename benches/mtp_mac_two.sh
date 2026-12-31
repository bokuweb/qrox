#!/usr/bin/env bash
# Compare the automatic two-proposal layout with the former six-position path.
set -euo pipefail
model=${1:?first Q6 GGUF shard}
[[ $(uname -s) == Darwin && $(uname -m) == arm64 ]] || exit 2
umask 077
log=$(mktemp)
trap 'rm -f "$log"' EXIT
export QROX_THREADS=4,4,4,4,4,4,4,4,4 QROX_PREDICT=64 QROX_QSA_FLASH_INPUTS=1
export QROX_MMAP_Q8=1 QROX_MTP="$model" QROX_MTP_COARSE=2 QROX_MTP_DRAFT=2
export QROX_MTP_PREFIX_PCT=95 QROX_MTP_KEEP_PCT=80 QROX_MTP_END=1
export QROX_MTP_SPLIT=1 QROX_MTP_GROUP_SPLIT=4
export QROX_EXPECT_IDS=profiles/m1-qwen4/story-q6-greedy.ids
for mode in old auto auto old; do
    unset QROX_LIVE_GDN
    expected=true
    if [[ $mode == old ]]; then
        export QROX_LIVE_GDN=0
        expected=false
    fi
    "${QROX_BIN:-target/release/qrox}" "$model" --generate profiles/m1-qwen4/story.ids >"$log"
    bash "$(dirname "$0")/check_greedy.sh" "$log"
    awk -v expected="$expected" -v mode="$mode" '
        /^seq=0 ids=/ {
            if (++seq == 1) ref = $0
            if ($0 != ref) bad = 1
        }
        /^live_mix=/ {
            if ($1 != "live_mix=" expected || $2 != "live_router=" expected) bad = 1
            layouts++
        }
        /^threads=/ { runs++ }
        /^(threads|mtp_calls|mtp_committed)=/ && layouts > 1 { print mode, $0 }
        END { if (bad || layouts != 9 || runs != 9 || seq != 9) exit 1 }
    ' "$log"
done
