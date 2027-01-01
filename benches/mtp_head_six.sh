#!/usr/bin/env bash
# Run from repository root. All rounds must reproduce the public greedy fixture.
set -euo pipefail
model=${1:?first Qwen4 UD-Q6_K GGUF shard}
threads=${QROX_THREADS:-32}
bin=${QROX_BIN:-target/release/qrox}
dir=$(mktemp -d)
trap 'rm -rf "$dir"' EXIT
export QROX_EXPECT_IDS=profiles/m1-qwen4/story-q6-greedy80.ids QROX_PREDICT=80
export QROX_QSA_FLASH_INPUTS=1 QROX_Q8_EVEN=1 QROX_THREADS="$threads,$threads,$threads,$threads" QROX_HEAD_COARSE=0,1,6,0 QROX_DRAFT_HEAD_COLUMNS=1
export QROX_MMAP_Q8=1 QROX_MTP="$model" QROX_MTP_COARSE=2 QROX_MTP_DRAFT=2
export QROX_MTP_PREFIX_PCT=95 QROX_MTP_KEEP_PCT=80 QROX_MTP_SPLIT=1 QROX_MTP_GROUP_SPLIT=4
export QROX_MTP_END=1 QROX_PROFILE_GDN_PAIR=1 QROX_PROFILE_MTP_EXPERTS=1 QROX_MTP_REJECT_HEAD=0
export QROX_MTP_COARSE_ROWS=${QROX_MTP_COARSE_ROWS:-32768} QROX_GDN_PREFIX=1
export QROX_LIVE_PLE=1 QROX_BORROW_PAIR=1 QROX_FUSE_GATE2=1 QROX_DRAFT_TRACE=1
"$bin" "$model" --generate profiles/m1-qwen4/story.ids >"$dir/log"
grep -E '^(head_coarse|threads=|mtp_committed=)' "$dir/log"
grep '^seq=0 ids=' "$dir/log" >"$dir/rounds"
[[ $(wc -l <"$dir/rounds") -eq 4 ]]
while IFS= read -r round; do
    printf '%s\n' "$round" >"$dir/round"
    bash benches/check_greedy.sh "$dir/round"
done <"$dir/rounds"
