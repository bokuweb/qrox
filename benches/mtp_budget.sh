#!/usr/bin/env bash
# Run from the repository root. Force both timing extremes, without asserting speed.
set -euo pipefail
cargo build --locked --release --bin qrox
bin="${CARGO_TARGET_DIR:-target}/release/qrox"
dir=$(mktemp -d "${TMPDIR:-/tmp}/qrox-budget.XXXXXX")
trap 'rm -rf "$dir"' EXIT
QROX_SYNTHETIC_MIXED=1 python3 synthetic_qwen4.py "$dir" 1 42
model="$dir/synthetic-00001-of-00002.gguf"
export QROX_THREADS=4 QROX_PREDICT=64 QROX_MMAP_Q8=1
python3 -c 'print(*(10000 + i * 3731 for i in range(41)))' > "$dir/input"
run() {
    "$bin" "$model" --generate "$dir/input" > "$dir/$1.out"
    grep '^seq=0 ids=' "$dir/$1.out" > "$dir/$1.ids"
    grep -E '^(mtp_single_us|mtp_calls=|threads=)' "$dir/$1.out"
    grep -q ' predicted=64 ' "$dir/$1.out"
}
unset QROX_MTP QROX_MTP_COARSE QROX_MTP_DRAFT QROX_MTP_ADAPTIVE QROX_MTP_SINGLE_US
run plain
export QROX_MTP="$model" QROX_MTP_COARSE=2 QROX_MTP_DRAFT=5 QROX_MTP_ADAPTIVE=1
for t in 1 10000000; do
    export QROX_MTP_SINGLE_US=$t
    run "$t"
    cmp "$dir/plain.ids" "$dir/$t.ids"
done
# First verification, 48 ordinary positions, a second verification, then a longer pause.
grep -q '^mtp_single_us=1 mtp_budget_pauses=2$' "$dir/1.out"
grep -q '^mtp_calls=2 ' "$dir/1.out"
grep -q '^mtp_single_us=10000000 mtp_budget_pauses=0$' "$dir/10000000.out"
