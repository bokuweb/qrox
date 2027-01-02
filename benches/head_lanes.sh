#!/usr/bin/env bash
# Single CPU sequence, one process per packing layout. Never print token IDs.
set -euo pipefail
umask 077
model=${1:?first GGUF shard}
prompt=${2:?prompt IDs}
expected=${3:?llama.cpp greedy output IDs}
bin=${QROX_BIN:-target/release/qrox}
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
awk '{for (i=1;i<=NF;i++) {if ($i !~ /^[0-9]+$/) exit 1; print $i}}' "$expected" >"$work/ref"
export QROX_PREDICT=$(awk 'END {print NR}' "$work/ref")
((QROX_PREDICT >= 2))
export QROX_THREADS=${QROX_THREADS:-32} QROX_MMAP_Q8=1
export QROX_HEAD16=1 QROX_HEAD_PANEL6=0 QROX_TILED_HEAD=1
for layout in 0 1 1 0; do
    QROX_HEAD_LANES=$layout "$bin" "$model" --generate "$prompt" >"$work/run"
    if ((layout)); then key=head_lanes; else key=head16; fi
    grep -E "^(${key})_pack_ms=.* ${key}_bytes=540344320( pair_lanes=false)?$" "$work/run"
    sed -n 's/^seq=0 ids=\[\([0-9, ]*\)\]$/\1/p' "$work/run" |
        awk -F ', *' '{for(i=1;i<=NF;i++)print $i}' >"$work/got"
    if ! cmp -s "$work/ref" "$work/got"; then
        echo "layout=$layout greedy ID check failed" >&2
        exit 1
    fi
    grep -E '^threads=[0-9]+ batch=1 .* per_seq_tps=.* head_ms=' "$work/run"
done
