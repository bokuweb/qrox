#!/usr/bin/env bash
# Run from repository root. All rounds must reproduce the public greedy fixture.
set -euo pipefail
model=${1:?first Qwen4 UD-Q6_K GGUF shard}
threads=${QROX_THREADS:-32}
bin=${QROX_BIN:-target/release/qrox}
dir=$(mktemp -d)
trap 'rm -rf "$dir"' EXIT
export QROX_EXPECT_IDS=profiles/m1-qwen4/story-q6-greedy80.ids QROX_PREDICT=80
export QROX_QSA_FLASH_INPUTS=1 QROX_Q8_EVEN=1 QROX_DRAFT_HEAD_COLUMNS=1
case ${2:-head} in
    head)
        rounds=4
        export QROX_HEAD_COARSE=0,1,6,0 ;;
    schedule)
        # Warm up, then four runs each with the three schedules interleaved.
        rounds=13
        export QROX_HEAD_COARSE=0
        export QROX_Q8_TASKS=2,2,8,8,8,8,2,8,2,8,8,2,8
        export QROX_Q8_GUIDED=0,0,0,1,1,0,0,0,0,1,1,0,0 ;;
    live-mix)
        # One warm-up, then ABBA BAAB. Hold the other width choices fixed.
        rounds=9
        export QROX_LIVE_GDN=1 QROX_LIVE_QSA=0 QROX_LIVE_COLUMNS=0
        export QROX_LIVE_MIX=0,0,1,1,0,1,0,0,1 QROX_MIX_PARALLEL=1
        export QROX_MTP_COARSE_ROWS=${QROX_MTP_COARSE_ROWS:-248320} ;;
    hc-pair|hc-short)
        rounds=1
        export QROX_HC16=1 QROX_HC_PANEL6=1 QROX_MTP_HEAD_MIX=1
        export QROX_LIVE_MIX=1 QROX_MIX_PARALLEL=1 QROX_LIVE_GDN=1 QROX_LIVE_QSA=1
        export QROX_HC_SHORT_PANEL=0 ;;
    shared-short)
        export QROX_LIVE_MIX=1 QROX_LIVE_GDN=1 QROX_LIVE_QSA=1 QROX_LIVE_ROUTER=1
        rounds=1
        export QROX_SHARED_PANEL6=1 QROX_MTP_DIRECT_ADD=0 QROX_MTP_JOIN=routed ;;
    gdn-short)
        rounds=1
        export QROX_GDN_PANEL6=1 QROX_GDN_OUT16=1 QROX_LIVE_GDN=1 ;;
    *) echo "expected head, schedule, live-mix, hc-pair, hc-short, shared-short or gdn-short" >&2; exit 2 ;;
esac
[[ $threads =~ ^[1-9][0-9]*$ ]] || exit 2
export QROX_THREADS="$threads"
for ((i=1; i<rounds; i++)); do QROX_THREADS+=",$threads"; done
export QROX_MMAP_Q8=1 QROX_MTP="$model" QROX_MTP_COARSE=2 QROX_MTP_DRAFT=2
export QROX_MTP_PREFIX_PCT=95 QROX_MTP_KEEP_PCT=80 QROX_MTP_SPLIT=1 QROX_MTP_GROUP_SPLIT=4
export QROX_MTP_END=1 QROX_PROFILE_GDN_PAIR=1 QROX_PROFILE_MTP_EXPERTS=1 QROX_MTP_REJECT_HEAD=0
export QROX_MTP_COARSE_ROWS=${QROX_MTP_COARSE_ROWS:-32768} QROX_GDN_PREFIX=1
export QROX_LIVE_PLE=1 QROX_BORROW_PAIR=1 QROX_FUSE_GATE2=1 QROX_DRAFT_TRACE=1
if [[ ${2:-head} == hc-pair || ${2:-head} == hc-short || ${2:-head} == shared-short || ${2:-head} == gdn-short ]]; then
    # Release the raw matrices in every process, including warmup.
    for enabled in 0 0 1 1 0; do
        echo "mode=$2 enabled=$enabled"
        if [[ $2 == shared-short ]]; then
            QROX_LIVE_COLUMNS=$enabled "$bin" "$model" --generate profiles/m1-qwen4/story.ids >"$dir/log"
            grep -Eq '^shared_panel_pack_ms=.* shared_panel_released_bytes=[1-9][0-9]*$' "$dir/log"
            grep -Eq '^decode_live=2 calls=[1-9]' "$dir/log"
            if [[ $enabled == 1 ]]; then
                grep -Eq '^mtp_join=Routed calls=[1-9]' "$dir/log"
            else
                grep -Eq '^mtp_join=Routed calls=0 ' "$dir/log"
            fi
            grep -E '^(shared_panel_pack_ms=|mtp_join=|usage=decode )' "$dir/log"
        elif [[ $2 == gdn-short ]]; then
            QROX_GDN_SHORT_PANEL=$enabled "$bin" "$model" --generate profiles/m1-qwen4/story.ids >"$dir/log"
            grep -Eq '^gdn16_released_bytes=[1-9][0-9]*$' "$dir/log"
            if [[ $enabled == 1 ]]; then
                grep -Eq '^gdn_short_width=[345] input_calls=[1-9][0-9]*$' "$dir/log"
            fi
        else
            if [[ $2 == hc-short ]]; then
                export QROX_HC_PAIR_DOWN=1 QROX_HC_SHORT_PANEL=$enabled
            else
                export QROX_HC_PAIR_DOWN=$enabled
            fi
            "$bin" "$model" --generate profiles/m1-qwen4/story.ids >"$dir/log"
            grep -Eq '^hc16_released_bytes=[1-9][0-9]*$' "$dir/log"
            if [[ $2 == hc-short && $enabled == 1 ]]; then
                grep -Eq '^hc_short_width=[345] calls=[1-9][0-9]*$' "$dir/log"
            fi
            if [[ $QROX_HC_PAIR_DOWN == 1 ]]; then
                grep -Eq '^hc_pair_down_calls=[1-9][0-9]*$' "$dir/log"
            fi
        fi
        [[ $(grep -c '^seq=0 ids=' "$dir/log") == 1 ]]
        bash benches/check_greedy.sh "$dir/log"
        grep -E '^(gdn16_|gdn_short_|hc16_|hc_short_|hc_pair_down_calls=|threads=|mtp_committed=|mtp_outcome=|decode_live=[2345] )' "$dir/log"
    done
    exit 0
fi
"$bin" "$model" --generate profiles/m1-qwen4/story.ids >"$dir/log"
if [[ ${2:-head} == schedule ]]; then
    [[ $(sed -n 's/^q8_tasks=//p' "$dir/log" | paste -sd, -) == "$QROX_Q8_TASKS" ]]
    [[ $(sed -n -e 's/^q8_guided=true$/1/p' -e 's/^q8_guided=false$/0/p' "$dir/log" | paste -sd, -) == "$QROX_Q8_GUIDED" ]]
fi
if [[ ${2:-head} == live-mix ]]; then
    [[ $(sed -n -e 's/^live_mix=true .*/1/p' -e 's/^live_mix=false .*/0/p' "$dir/log" | paste -sd, -) == "$QROX_LIVE_MIX" ]]
    [[ $(grep -Ec '^decode_live=2 calls=[1-9]' "$dir/log") == "$rounds" ]]
fi
grep -E '^(live_mix=|decode_live=2 |mtp_calls=|mtp_head_rows=|mtp_outcome=|q8_tasks=|q8_guided=|gdn_pair_rows=|head_coarse|threads=|mtp_committed=)' "$dir/log"
grep '^seq=0 ids=' "$dir/log" >"$dir/rounds"
[[ $(wc -l <"$dir/rounds") -eq $rounds ]]
while IFS= read -r round; do
    printf '%s\n' "$round" >"$dir/round"
    bash benches/check_greedy.sh "$dir/round"
done <"$dir/rounds"
