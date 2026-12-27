#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if ! grep -qw avx512_vnni /proc/cpuinfo 2>/dev/null; then
    echo "Combined Expert profiling requires Linux with AVX-512 VNNI" >&2
    exit 2
fi
# Keep ablation flags and inherited kernel overrides out of both arms.
for name in ${!QROX_@} ${!PROFILE_@}; do unset "$name"; done
export QROX_PACK=1 QROX_Q4=1 QROX_Q6=1 QROX_IQ4=1 QROX_IQ_OFFSET=1 QROX_IQ_PREBIAS=1 QROX_IQ_PAIR=1 QROX_VECTOR_BIAS=1
export QROX_PAIR_FACTORS=1 QROX_Q6_FACTORS=1 QROX_EXPERT_WIDTH=auto
export QROX_FOLD_SUMS=1 QROX_JOIN_SCALES=1 QROX_PAIR_LOOK=1 QROX_GROUP_BIAS=1
export PROFILE_Q6=1 PROFILE_PREFILL=1 PROFILE_ALL_BATCHES=1
export PROFILE_ROUTES=profiles/m1-qwen4/ledger.routes
if [[ ${3:-} == shared6 ]]; then
    export QROX_COMPARE_SHARED6=1 PROFILE_SIX=profiles/m1-qwen4/six.routes
    exec ./profile.sh "$1" "$2"
fi
if [[ ${3:-} == mtp5 ]]; then
    unset PROFILE_ROUTES PROFILE_PREFILL PROFILE_ALL_BATCHES
    export PROFILE_DECODE=1 PROFILE_FIVE=profiles/m1-qwen4/mtp5.routes QROX_COMPARE_SIX=1
    exec ./profile.sh "$1" "$2"
fi
if [[ ${3:-} == prompt ]]; then
    unset PROFILE_ALL_BATCHES
    export QROX_EXPERT_WIDTH=wide QROX_TILE_VNNI=1
    for k in 8 4 6; do
        echo "Ledger top-k=$k"
        PROFILE_PROMPT_EXPERTS=$k ./profile.sh "$1" "$2"
    done
    exit 0
fi
if [[ ${3:-} == bits || ${3:-} == sparse || ${3:-} == cluster || ${3:-} == six || ${3:-} == six-upstream ]]; then
    unset PROFILE_ROUTES PROFILE_PREFILL PROFILE_ALL_BATCHES
    export PROFILE_DECODE=1 PROFILE_SIX=profiles/m1-qwen4/six.routes
    if [[ $3 == bits || $3 == sparse ]]; then
        if [[ $3 == bits ]]; then export QROX_SPARSE_MODE=bits; fi
        export QROX_COMPARE_SIX=1 QROX_COMPARE_SPARSE=1
    elif [[ $3 == cluster ]]; then
        export QROX_COMPARE_SIX=1 QROX_COMPARE_CLUSTER=1
    elif [[ $3 == six ]]; then
        export QROX_COMPARE_SIX=1
    else
        echo "base = upstream, qrox = packed six columns"
        export QROX_SHARE_SIX=1
    fi
    exec ./profile.sh "$1" "$2"
fi
if [[ ${3:-} == tile6 || ${3:-} == single6 || ${3:-} == vnni6 ]]; then
    export QROX_EXPERT_WIDTH=wide QROX_TILE_PAIR6=1
    if [[ $3 != tile6 ]]; then export QROX_TILE_VNNI=1 QROX_COMPARE_VNNI=1; fi
    if [[ $3 == single6 ]]; then export QROX_TILE_PAIR6=0; fi
    set -- "$1" "$2"
    build/verify 32
    export QROX_COMPARE_HOT=1 QROX_COMPARE_TILE6=1
    unset PROFILE_ALL_BATCHES
    exec ./profile.sh "$@"
fi
if [[ ${3:-} == align ]]; then
    export QROX_COMPARE_ALIGN=1 QROX_ALIGN_WORDS=1
    build/verify 32
    exec ./profile.sh "$1" "$2"
fi
if [[ ${3:-} == mins ]]; then
    export QROX_EXPERT_WIDTH=wide QROX_TILE_MINS=1 QROX_TILE_VNNI=1
    set -- "$1" "$2"
    build/verify 32
    export QROX_COMPARE_HOT=1 QROX_COMPARE_MINS=1
    unset PROFILE_ALL_BATCHES
    exec ./profile.sh "$@"
fi
if [[ ${3:-} == minimum ]]; then
    export QROX_EXPERT_WIDTH=wide QROX_TILE_MIN=16
    set -- "$1" "$2"
    build/verify 32
    export QROX_COMPARE_HOT=1 QROX_COMPARE_MIN=1
    unset PROFILE_ALL_BATCHES
    exec ./profile.sh "$@"
fi
if [[ ${3:-} == strip ]]; then
    [[ $1 == 2 ]] || exit 2
    export QROX_TILE_VNNI=1 QROX_COMPARE_HOT=1 QROX_COMPARE_STRIP=1
    unset PROFILE_ALL_BATCHES
    exec ./profile.sh "$1" "$2"
fi
if [[ ${3:-} == wide ]]; then
    export QROX_EXPERT_WIDTH=wide
    set -- "$1" "$2"
    build/verify 32
    export QROX_COMPARE_HOT=1 QROX_COMPARE_WIDE=1
    unset PROFILE_ALL_BATCHES
    exec ./profile.sh "$@"
fi
if [[ ${3:-} == hot ]]; then
    export QROX_EXPERT_WIDTH=hot
    set -- "$1" "$2"
    build/verify 32
    echo "base = upstream, qrox = hot Expert tiles"
    ./profile.sh "$@"
    export QROX_COMPARE_HOT=1
    unset PROFILE_ALL_BATCHES
    exec ./profile.sh "$@"
fi
build/packed
build/verify
echo "base = upstream, qrox = combined packed Experts, auto width"
exec ./profile.sh "$@"
