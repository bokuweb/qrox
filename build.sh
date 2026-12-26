#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
rev=525dba5653262812d0a607e9ef1d81a9c74a2fee
mkdir -p build
base="$PWD/build/upstream"
fast="$PWD/build/patched"
if [[ ! -d "$base/.git" ]]; then
    git init -q "$base"
fi
if ! git -C "$base" cat-file -e "$rev^{commit}" 2>/dev/null; then
    git -C "$base" fetch --depth=1 https://github.com/ggml-org/llama.cpp.git "$rev"
fi
git -C "$base" checkout --detach "$rev"
git -C "$base" diff --quiet HEAD || { echo 'Baseline source is modified' >&2; exit 1; }
if [[ ! -e "$fast/.git" ]]; then
    git -C "$base" worktree add --detach "$fast" "$rev"
fi
test "$(git -C "$fast" rev-parse HEAD)" = "$rev"
if git -C "$fast" diff --quiet HEAD; then
    git -C "$fast" apply "$PWD/ggml.patch"
fi
git -C "$fast" diff HEAD | cmp - ggml.patch
cargo test --locked
rustc --edition 2021 --crate-type lib -C opt-level=3 -C target-cpu=native -C panic=abort --emit=obj src/lib.rs -o build/plan.o
args=(-DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DGGML_METAL=OFF -DGGML_BLAS=OFF -DGGML_OPENMP=OFF -DGGML_CUDA=OFF -DBUILD_SHARED_LIBS=ON -DLLAMA_BUILD_TESTS=OFF)
prefetch=""
if [[ ${QROX_PREFETCH:-0} == 1 ]]; then prefetch="-DQROX_PREFETCH"; fi
cmake -S "$fast" -B build/qrox -DCMAKE_C_FLAGS="${CFLAGS:-} $prefetch" "${args[@]}" -DQROX_DIR="$PWD" -DQROX_OBJ="$PWD/build/plan.o"
cmake --build build/qrox -j "${JOBS:-8}" --target ggml
lib="$PWD/build/qrox/bin"
"${CXX:-c++}" -O3 -march=native -I"$fast/ggml/src" -std=c++17 -I"$fast/ggml/include" packed.cpp -L"$lib" -Wl,-rpath,"$lib" -lggml -lggml-cpu -lggml-base -o build/packed
build/packed
"${CXX:-c++}" -O2 -std=c++17 -I"$fast/ggml/include" verify.cpp -L"$lib" -Wl,-rpath,"$lib" -lggml -lggml-cpu -lggml-base -o build/verify
build/verify
cmake -S "$base" -B build/base "${args[@]}"
if [[ ${1:-} == --verify-only ]]; then
    cmake --build build/base -j "${JOBS:-8}" --target ggml
    exit 0
fi
for variant in qrox base; do
    cmake --build "build/$variant" -j "${JOBS:-8}" --target llama-batched-bench llama-completion
done
