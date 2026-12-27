#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
lib="$PWD/build/qrox/bin"
"${CXX:-c++}" -O2 -std=c++17 -Ibuild/patched/ggml/include hc-rows.cpp -L"$lib" -Wl,-rpath,"$lib" -lggml -lggml-cpu -lggml-base -o build/hc-rows
dir=$(mktemp -d)
trap 'rm -rf "$dir"' EXIT
if (( $# == 0 )); then set -- 2 7 32; fi
for threads in "$@"; do
    for flag in 0 1; do
        echo "QROX_HC_ROWS=$flag threads=$threads"
        QROX_HC_ROWS=$flag build/hc-rows "$threads" >"$dir/$flag"
    done
    cmp "$dir/0" "$dir/1"
    echo "identical threads=$threads"
done
