#!/usr/bin/env bash
set -euo pipefail
./build.sh --dense-only
lib="$PWD/build/qrox/bin"
"${CXX:-c++}" -O3 -std=c++17 -Ibuild/patched/ggml/include profile.cpp -L"$lib" -Wl,-rpath,"$lib" -lggml -lggml-cpu -lggml-base -o build/profile-pair
export PROFILE_PAIR=1 PROFILE_DECODE=1
for pool in 256 32; do
    if [[ $pool == 32 ]]; then export PROFILE_HOT=1; else unset PROFILE_HOT; fi
    i=0
    for mode in 56-panel 56-pair 56-pair 56-panel; do
        f=build/pair-$pool-$i
        QROX_RUST_EXPERT=$mode build/profile-pair "${1:-4}" "${2:-96}" >"$f" 2>"$f.err" || { cat "$f.err"; exit 1; }
        if [[ $mode == 56-pair ]]; then grep -q 'QROX_Q6_PAIR active' "$f.err"; fi
        diff <(cut -d, -f1-4,7 build/pair-$pool-0) <(cut -d, -f1-4,7 "$f")
        grep ',8,' "$f" | sed "s/^/pair_profile pool=$pool mode=$mode /"
        i=$((i+1))
    done
done
