#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
threads=${1:-8}
reps=${2:-100}
dir=$(mktemp -d "$PWD/build/profile.XXXXXX")
echo "$dir"
compare=${QROX_COMPARE_ROWS:-0}
if [[ $compare == 1 ]]; then
    export QROX_PACK=${QROX_PACK:-1}
    echo "base = fixed packed rows, qrox = dynamic packed rows (mode ${QROX_ROW_MODE:-1})"
fi
for v in base qrox; do
    lib="$PWD/build/$v/bin"
    if [[ $compare == 1 ]]; then lib="$PWD/build/qrox/bin"; fi
    "${CXX:-c++}" -O3 -std=c++17 -Ibuild/upstream/ggml/include profile.cpp -L"$lib" -Wl,-rpath,"$lib" -lggml -lggml-cpu -lggml-base -o "$dir/$v"
done
if [[ $compare != 1 && ${QROX_PACK:-0} == 1 ]]; then
    export PROFILE_REFERENCE="$dir"
    trap 'rm -f "$dir"/ref_*' EXIT
fi
i=0
for v in base qrox qrox base; do
    i=$((i+1))
    if [[ $i == 1 ]]; then export PROFILE_WRITE=1; else unset PROFILE_WRITE; fi
    if [[ $v == qrox && ${QROX_PACK:-0} == 1 ]]; then export PROFILE_PACK=1; else unset PROFILE_PACK; fi
    if [[ $compare == 1 ]]; then
        export PROFILE_PACK=1 QROX_DYNAMIC=0
        if [[ $v == qrox ]]; then export QROX_DYNAMIC=${QROX_ROW_MODE:-1}; fi
    fi
    "$dir/$v" "$threads" "$reps" > "$dir/$v.$i.csv"
done
python3 summarize.py "$dir"
