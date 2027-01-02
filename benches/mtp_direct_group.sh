#!/usr/bin/env bash
# One warmup, ABBA BAAB. Compare the routed Q6 down destination or scheduling.
set -euo pipefail
model=${1:?first Qwen4 UD-Q6_K GGUF shard}
threads=${QROX_THREADS:-32}
[[ $threads =~ ^[1-9][0-9]*$ ]]
bin=${QROX_BIN:-target/release/qrox}
export QROX_THREADS=$threads,$threads,$threads,$threads,$threads,$threads,$threads,$threads,$threads
export QROX_QSA_FLASH_INPUTS=1 QROX_Q8_EVEN=1 QROX_Q8_TASKS=8
export QROX_DRAFT_HEAD_COLUMNS=1 QROX_MMAP_Q8=1 QROX_MTP="$model" QROX_MTP_COARSE=2
export QROX_MTP_SPLIT=1 QROX_MTP_GROUP_SPLIT=4 QROX_MTP_STACK_PAIR=0 QROX_MTP_STAGE_DOWN=0
export QROX_MTP_DRAFT=5 QROX_MTP_PREFIX_PCT=75 QROX_MTP_KEEP_PCT=55 QROX_MTP_DEEP_KEEP_PCT=75 QROX_MTP_CHAIN_GATE=1 QROX_MTP_FIRST_PCT=40 QROX_GDN_INPUT_PAIR=1 QROX_GDN_REUSE_PAIR=1 QROX_MIX_RMS_LANES=0 QROX_GDN_BORROW_Z=1
export QROX_MTP_END=1 QROX_PROFILE_GDN_PAIR=1 QROX_PROFILE_MTP_EXPERTS=1 QROX_MTP_REJECT_HEAD=0
export QROX_MTP_COARSE_ROWS=32768 QROX_MTP_LIVE_RUN=1
export QROX_DRAFT_TRACE=1
export QROX_PREDICT=64
case ${QROX_COMPARE_FULL_SPLIT:-0}:${QROX_COMPARE_ROUTER_FIRST:-0}:${QROX_COMPARE_FLAT_TWO:-0} in
    0:0:1) export QROX_MTP_DIRECT_GROUP=0 QROX_MTP_STACK_PAIR=1 QROX_MTP_FLAT_TWO=0,0,1,1,0,1,0,0,1 ;;
    1:0:0) export QROX_MTP_DIRECT_GROUP=0 QROX_MTP_FULL_SPLIT=0,0,1,1,0,1,0,0,1 ;;
    0:0:0) export QROX_MTP_DIRECT_GROUP=0,0,1,1,0,1,0,0,1 ;;
    0:1:0) export QROX_MTP_DIRECT_GROUP=0
       export QROX_MTP_JOIN=routed,routed,router_first,router_first,routed,router_first,routed,routed,router_first ;;
    *) exit 2 ;;
esac
dir=$(mktemp -d)
trap 'rm -rf "$dir"' EXIT
for p in story variable; do
    echo "prompt=$p"
    export QROX_EXPECT_IDS=profiles/m1-qwen4/$p-q6-greedy.ids
    "$bin" "$model" --generate "profiles/m1-qwen4/$p.ids" >"$dir/log"
    bash benches/check_greedy.sh "$dir/log"
    [[ $(grep '^seq=0 ids=' "$dir/log" | sort -u | wc -l) -eq 1 ]]
    [[ $(grep -c '^seq=0 ids=' "$dir/log") -eq 9 ]]
    if [[ ${QROX_COMPARE_FLAT_TWO:-0} == 1 ]]; then
        awk '/^mtp_flat_two=/ {
            ++n
            enabled=(n==3 || n==4 || n==6 || n==9)
            if ($1 != "mtp_flat_two=" (enabled ? "true" : "false")) bad=1
            if (enabled ? $2 !~ /^calls=[1-9][0-9]*$/ : $2 != "calls=0") bad=1
        } END { if (bad || n!=9) exit 1 }' "$dir/log"
        grep -E '^(mtp_flat_two=|mtp_expert_width=2 |mtp_expert_split=)' "$dir/log"
    elif [[ ${QROX_COMPARE_FULL_SPLIT:-0} == 1 ]]; then
        awk '/^mtp_full_split=/ {
            ++n
            mode=(n==3 || n==4 || n==6 || n==9) ? "true" : "false"
            if ($1 != "mtp_full_split=" mode) bad=1
        } END { if (bad || n!=9) exit 1 }' "$dir/log"
        grep -E '^(mtp_full_split=|mtp_expert_width=6 |mtp_expert_split=)' "$dir/log"
    elif [[ ${QROX_COMPARE_ROUTER_FIRST:-0} == 1 ]]; then
        awk '
            /^mtp_join=/ {
                ++n
                mode=(n==3 || n==4 || n==6 || n==9) ? "RouterFirst" : "Routed"
                if ($1 != "mtp_join=" mode || $2 !~ /^calls=[1-9][0-9]*$/) bad=1
                if (n==1) calls=$2
                if ($2 != calls) bad=1
            }
            /^mtp_router_ms=/ { if (++reports!=n || substr($1,15)+0<=0) bad=1 }
            END { if (bad || n!=9 || reports!=9) exit 1 }
        ' "$dir/log"
        grep -E '^(mtp_join=|mtp_router_ms=|mtp_expert_split=)' "$dir/log"
    else
        [[ $(grep -c '^mtp_direct_group=false$' "$dir/log") -eq 5 ]]
        [[ $(grep -c '^mtp_direct_rows=[1-9]' "$dir/log") -eq 4 ]]
    fi
    grep -E '^(threads=|mtp_direct_|usage=decode |mtp_committed=|mtp_calls=)' "$dir/log"
done
