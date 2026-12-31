#!/usr/bin/env bash
# Rebuild both captures in a new directory so older logs cannot label a new reference.
set -euo pipefail
if [[ $# != 5 ]]; then
    echo "usage: $0 LLAMA_RESIDUAL QROX FIRST_SHARD PROMPT_IDS NEW_DIR" >&2
    exit 1
fi
dir=$5
# Isolation needs the entire reference in one Rust prefill tile.
tokens=$(wc -w <"$4")
(( tokens >= 1 && tokens <= 480 )) || exit 2
if (( tokens > 240 )); then export QROX_PREFILL480=1
elif (( tokens > 120 )); then export QROX_PREFILL240=1
elif (( tokens > 30 )); then export QROX_PREFILL120=1
fi
mkdir -- "$dir"
export QROX_ISOLATE_LAYERS=1 QROX_THREADS=4 QROX_PREDICT=1 QROX_MMAP_Q8=1
export QROX_QSA_FLASH_INPUTS=1
for mode in auto off; do
    base=$dir/$mode
    QROX_REFERENCE_FLASH=$mode "$1" "$3" "$base.bin" 0 <"$4" >"$base.top" 2>"$base.ref.log"
    QROX_REFERENCE="$base.bin" "$2" "$3" --generate "$4" >"$base.out" 2>"$base.layers"
    grep -E 'flash_attn +=' "$base.ref.log"
    cat "$base.top"
    test "$(grep -c '^residual_rows=' "$base.layers")" = 40
    test "$(grep -c '^layer=' "$base.layers")" = 40
done
(cd "$dir" && shasum -a 256 auto.* off.* >SHA256SUMS)
