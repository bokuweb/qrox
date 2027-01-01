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
mode=shadow
export QROX_MTP_DRAFT=2
if [[ ${QROX_MTP_SHADOW_BRANCH:-0} == 1 ]]; then
    : "${QROX_SHADOW_WIDTH_MS:?six width costs required}"
    mode=branch
    export QROX_MTP_DRAFT=5
fi
if [[ ${QROX_MTP_SHADOW_MIX:-0} == 1 && $mode != branch ]]; then
    echo 'Mixer diagnostics require QROX_MTP_SHADOW_BRANCH=1' >&2
    exit 1
fi
rustc --edition 2021 "benches/mtp_$mode.rs" -o "$work/stats"
export QROX_THREADS=${QROX_THREADS:-4} QROX_QSA_FLASH_INPUTS=1 QROX_MMAP_Q8=1
export QROX_MTP="$model" QROX_MTP_COARSE=2 QROX_MTP_COARSE_ROWS=${QROX_MTP_COARSE_ROWS:-32768}
export QROX_MTP_PREFIX_PCT=95 QROX_MTP_KEEP_PCT=80
export QROX_MTP_SPLIT=1 QROX_MTP_GROUP_SPLIT=4 QROX_MTP_END=1
export QROX_MTP_REJECT_HEAD=0 QROX_MTP_SHADOW=1
if [[ ${QROX_MTP_ROUTE_FLOOR:-0} == 1 ]]; then
    [[ $mode == branch ]] || { echo 'Route replay requires QROX_MTP_SHADOW_BRANCH=1' >&2; exit 1; }
    : "${QROX_TARGET_SHARDS:?colon-separated GGUF paths required}"
    # Raw IDs are input-dependent. Keep both streams private and ephemeral.
    QROX_PROFILE_MTP_EXPERTS=1 QROX_TRACE_ROUTE_IDS=1 QROX_TRACE_SCALAR_ROUTES=1 \
        "${CARGO_TARGET_DIR:-target}/release/qrox" "$model" --generate "$prompt" >"$work/run" 2>"$work/run.routes"
else
    "${CARGO_TARGET_DIR:-target}/release/qrox" "$model" --generate "$prompt" >"$work/run"
fi
bash benches/check_greedy.sh "$work/run"
grep -E '^(mtp_calls=|usage=decode)' "$work/run"
test "$(grep -c "^mtp_${mode}=" "$work/run")" -eq "$((QROX_PREDICT-1))"
if [[ ${QROX_MTP_SHADOW_MIX:-0} == 1 ]]; then
    test "$(grep -c '^mtp_mix=' "$work/run")" -eq "$((QROX_PREDICT-1))"
fi
"$work/stats" <"$work/run"
if [[ ${QROX_MTP_ROUTE_FLOOR:-0} == 1 ]]; then
    ln "$work/run" "$work/run.raw"
    ln "$work/run" "$work/run.branch"
    QROX_VERIFIED_ROUTES="$work/run.routes" cargo test --locked --bin qrox profile_verified_routes \
        -- --ignored --nocapture >"$work/replay" 2>&1 || { echo 'Route replay failed' >&2; exit 1; }
    grep '^verified_' "$work/replay" | sed -E 's/ path=[^ ]+//'
fi
if [[ ${QROX_MTP_SHADOW_BIAS:-0} == 1 ]]; then
    # Reconstruct the uncorrected one-token policy from independent shadow
    # rows. Positions skipped after a hit cannot supply a bias update.
    awk -F '[ =]+' '
    /^mtp_shadow=/ && $2+0==pos+0 {
        pos+=1+($6>0)
        base++
    }
    /^mtp_bias=/ {
        if (NF!=12 || $7!="hits" || $9!="gained" || $11!="lost" ||
            seen[$2,$4]++ || $6+$8<n || $6+$8>n+1 || $10>$8 || $12>$6-$8) exit 1
        if ($2==0 && $4==0) {
            if ($6!=base || $10 || $12) exit 1
            control++
        } else if (!(($2==0.125 || $2==0.5 || $2==1) &&
                     ($4==0.125 || $4==0.5 || $4==1))) exit 1
        count++
        print
    }
    END { if (count!=10 || control!=1) exit 1 }
    ' n="$((QROX_PREDICT-1))" "$work/run"
fi
