#!/usr/bin/env bash
# Compare Rust greedy single-stream modes. Keep all prompt and output IDs private.
set -euo pipefail
if [[ $# != 2 ]]; then
    echo "usage: $0 model-00001.gguf prompt-token-ids.txt" >&2
    exit 2
fi
model=$1
prompt=$2
bin=${QROX_BIN:-target/release/qrox}
export QROX_THREADS=${QROX_THREADS:-32} QROX_PREDICT=${QROX_PREDICT:-128}
export QROX_MMAP_Q8=1
umask 077
dir=$(mktemp -d)
trap 'rm -rf "$dir"' EXIT
draft=${QROX_MTP:-$model}
run_mode() (
    mode=$1
    unset QROX_MTP QROX_MTP_COARSE QROX_MTP_DRAFT
    export QROX_MTP_ADAPTIVE=0 QROX_MTP_HISTORY_TAIL=0 QROX_LOOKUP=0 QROX_DRAFT_ADAPTIVE=0
    case $mode in
        mtp|mtp_prefix|mtp_copy|seed|hybrid*) export QROX_MTP="$draft" QROX_MTP_COARSE=2 QROX_MTP_DRAFT=1 ;;
    esac
    case $mode in
        mtp_copy|mtp_prefix)
            export QROX_PROFILE_GDN_PAIR=1 QROX_GDN_PAIR_ROWS=0 QROX_GDN_PREFIX=0
            if [[ $mode == mtp_prefix ]]; then export QROX_GDN_PREFIX=1; fi ;;
    esac
    case $mode in seed|hybrid*) export QROX_MTP_HISTORY_TAIL=1 ;; esac
    case $mode in lookup*|hybrid*) export QROX_LOOKUP=1 ;; esac
    case $mode in *_wide) export QROX_DRAFT_ADAPTIVE=1 ;; esac
    "$bin" "$model" --generate "$prompt" > "$dir/log"
    grep '^seq=0 ids=' "$dir/log" > "$dir/out"
    [[ $(wc -l < "$dir/out") -eq 1 ]]
    if [[ $mode == warmup ]]; then
        mv "$dir/out" "$dir/ref"
        exit 0
    fi
    if ! cmp -s "$dir/ref" "$dir/out"; then
        echo "mode=$mode output IDs differ from Rust greedy" >&2
        exit 1
    fi
    if [[ $mode == mtp_copy || $mode == mtp_prefix ]]; then
        awk -v prefix="$QROX_GDN_PREFIX" '
            /^gdn_pair_rows=0 / {
                split($2, i, "=")
                split($3, o, "=")
                split($4, d, "=")
                ok = (i[2] > 0 && o[2] == i[2] && d[1] == "direct_calls" && d[2] == prefix * (i[2] + o[2]))
            }
            END {exit !ok}
        ' "$dir/log" || { echo "mode=$mode GDN path not exercised" >&2; exit 1; }
    fi
    echo "mode=$mode ids_equal=true"
    grep -E '^(threads=|gdn_pair_rows=|blocks=|lookup |mtp_(expert_split=|calls=|outcome=|committed=|head_rows=|coarse_pack_ms=))' "$dir/log"
)
run_mode warmup
if [[ ${QROX_COMPARE_GDN_PREFIX:-0} == 1 ]]; then
    for mode in plain mtp_copy mtp_prefix mtp_prefix mtp_copy plain; do
        run_mode "$mode"
    done
    exit 0
fi
for mode in plain mtp seed lookup hybrid lookup_wide hybrid_wide \
            hybrid_wide lookup_wide hybrid lookup seed mtp plain; do
    run_mode "$mode"
done
