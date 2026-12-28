#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
lib="$PWD/build/qrox/bin"
"${CXX:-c++}" -std=c++17 -O3 -Ibuild/patched/{include,ggml/include,vendor} fused-six.cpp -L"$lib" -Wl,-rpath,"$lib" -lllama -lggml -lggml-cpu -lggml-base -o build/fused-six
