#!/usr/bin/env bash
# Paired, same-binary comparison of the 512-row Q6 down tiles.
set -euo pipefail
dir=$(mktemp -d)
trap 'rm -rf "$dir"' EXIT
bin=${CARGO_TARGET_DIR:-target}/release/qrox
export QROX_SYNTHETIC_MIXED=1 QROX_SYNTHETIC_HOT=${QROX_SYNTHETIC_HOT:-1}
echo "synthetic_hot=$QROX_SYNTHETIC_HOT"
python3 synthetic_qwen4.py "$dir" 1 42
model="$dir/synthetic-00001-of-00002.gguf"
python3 -c 'print(*(10000 + i * 3731 for i in range(41)))' > "$dir/input"
export QROX_THREADS=4 QROX_PREDICT=${QROX_PREDICT:-32} QROX_MMAP_Q8=1 QROX_QSA_FLASH_INPUTS=1
"$bin" "$model" --generate "$dir/input" >"$dir/plain"
grep '^seq=0 ids=' "$dir/plain" >"$dir/ref"
export QROX_MTP="$model" QROX_MTP_DRAFT=1 QROX_MTP_COARSE=2 QROX_MTP_COARSE_ROWS=32768
export QROX_MTP_SPLIT=1 QROX_MTP_GROUP_SPLIT=4 QROX_MTP_STACK_PAIR=1 QROX_MTP_END=1
export QROX_MTP_REJECT_HEAD=0 QROX_PROFILE_MTP_EXPERTS=1 QROX_MTP_Q6_TWO=off
export QROX_LIVE_GDN=1 QROX_LIVE_QSA=1 QROX_GDN_FIXED_TWO=0 QROX_MTP_ADAPT_ROWS=0
for mode in warm A B B A B A A B; do
    stage=false
    if [[ $mode == A ]]; then stage=true; fi
    log="$dir/run"
    export QROX_MTP_STAGE_DOWN=0
    if [[ $stage == true ]]; then export QROX_MTP_STAGE_DOWN=1; fi
    "$bin" "$model" --generate "$dir/input" >"$log"
    grep '^seq=0 ids=' "$log" | cmp "$dir/ref" -
    grep -qx "mtp_stage_down=$stage" "$log"
    grep -qx 'mtp_stack_pair=true' "$log"
    grep -qx 'mtp_q6_two_gate=false down=false' "$log"
    grep -Eq '^mtp_pair_projection=q6_down .*paired_bytes=[1-9]' "$log"
    {
        grep '^mtp_calls=' "$log" | cut -d']' -f1
        grep '^mtp_pair_projection=' "$log"
        grep '^mtp_expert_split=' "$log" | cut -d' ' -f2-5
    } >"$dir/counts"
    if [[ $mode == warm ]]; then cp "$dir/counts" "$dir/control"; fi
    cmp "$dir/control" "$dir/counts"
    echo "mode=$mode"
    grep -E '^(threads=|mtp_calls=|mtp_committed=|mtp_outcome=|mtp_pair_projection=q6_down |mtp_expert_width=2 |mtp_expert_split=)' "$log"
done
