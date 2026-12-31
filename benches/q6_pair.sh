#!/usr/bin/env bash
set -euo pipefail
./build.sh --dense-only
lib="$PWD/build/qrox/bin"
"${CXX:-c++}" -O3 -std=c++17 -Ibuild/patched/ggml/include profile.cpp -L"$lib" -Wl,-rpath,"$lib" -lggml -lggml-cpu -lggml-base -o build/profile-pair
export PROFILE_PAIR=1 PROFILE_DECODE=1
q=6
paired=56-pair
if [[ ${PROFILE_PAIR_Q5:-0} == 1 ]]; then
    q=5
    paired=56-pair-all
else
    unset PROFILE_PAIR_Q5
fi
base=56-panel
marker="QROX_Q${q}_PAIR active"
if [[ ${PROFILE_PAIR_FOLD:-0} == 1 ]]; then
    [[ $q == 6 ]]
    base=56-pair
    paired=56-pair-fold
    marker="QROX_Q6_PAIR_FOLD active"
fi
if [[ ${PROFILE_PAIR_DOWN:-0} == 1 ]]; then
    [[ $q == 6 ]]
    base=56-pair
    paired=56-pair-down
    marker="QROX_Q6_PAIR_FOLD active"
fi
if [[ ${PROFILE_GROUP:-0} == 1 ]]; then
    [[ $q == 6 ]]
    base=56-pair-down
    paired=56-group-down
    marker="QROX_Q6_PAIR active"
fi
pools=(256 32)
width=8
if [[ ${PROFILE_PAIR_REPLAY:-0} == 1 ]]; then
    pools=(six ledger)
elif [[ -n ${PROFILE_EIGHT:-} ]]; then
    pools=(eight)
fi
for pool in "${pools[@]}"; do
    case $pool in
        six) export PROFILE_SIX=profiles/m1-qwen4/six.routes; width=6 ;;
        ledger) unset PROFILE_SIX; export PROFILE_EIGHT=profiles/m1-qwen4/ledger.routes; width=8 ;;
    esac
    if [[ $pool == 32 ]]; then export PROFILE_HOT=1; else unset PROFILE_HOT; fi
    # Compare every element outside of timed runs. No repack buffer is installed.
    ref=$(mktemp -d)
    for mode in ggml "$base"; do
        QROX_Q6=1 PROFILE_REFERENCE="$ref" PROFILE_WRITE=1 QROX_RUST_EXPERT=$mode build/profile-pair "${1:-4}" 24 >/dev/null
        for k in 512 2048; do
            for b in 1 "$width"; do test -s "$ref/ref_q${q}_K_${k}_$b"; done
        done
        strict=0
        if [[ $mode == "$base" ]]; then strict=1; fi
        QROX_Q6=1 PROFILE_REFERENCE="$ref" QROX_COMPARE_SHARED6=$strict QROX_RUST_EXPERT="$paired" build/profile-pair "${1:-4}" 24
    done
    rm -f "$ref"/ref_q${q}_K_*
    rmdir "$ref"
    i=0
    for mode in ggml "$base" "$paired" "$paired" "$base" ggml; do
        f=build/pair-$pool-$i
        QROX_RUST_EXPERT=$mode build/profile-pair "${1:-4}" "${2:-96}" >"$f" 2>"$f.err" || { cat "$f.err"; exit 1; }
        if [[ $mode == "$paired" ]]; then grep -q "$marker" "$f.err"; fi
        if [[ $mode == 56-group-down ]]; then grep -q "QROX_Q6_GROUP active down" "$f.err"; fi
        if [[ $mode == 56-pair-down ]]; then grep -q "QROX_Q6_PAIR active" "$f.err"; fi
        if [[ $mode != ggml ]]; then
            diff <(cut -d, -f1-4,7 build/pair-$pool-1) <(cut -d, -f1-4,7 "$f")
        fi
        grep -E "^q${q}_K,[0-9]+,(1|$width)," "$f" | sed "s/^/pair_profile pool=$pool mode=$mode /"
        i=$((i+1))
    done
done
