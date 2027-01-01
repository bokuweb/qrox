#!/usr/bin/env bash
# Replay a captured mtp_divergence.sh case with progressively longer reference prefixes.
set -euo pipefail
if [[ $# != 2 ]]; then
    echo "usage: $0 model capture_directory" >&2
    exit 2
fi
d=$2
read -r prompt expected <"$d/meta"
export QROX_REPLAY_PREFILL=$prompt QROX_ISOLATE_LAYERS=1 QROX_REFERENCE="$d/all.bin"
export QROX_QSA_FLASH_INPUTS=1 QROX_PREFILL120=1 QROX_PREDICT=1 QROX_MMAP_Q8=1
export QROX_REPLAY_LAYERS=${QROX_REPLAY_LAYERS:-none,0:1,0:2,0:3,0:4,0:10,0:20,0:30,all,none}
threads=${QROX_THREADS:-4}
export QROX_THREADS=$threads
for ((i=0;i<${#QROX_REPLAY_LAYERS};i++)); do
    if [[ ${QROX_REPLAY_LAYERS:i:1} == , ]]; then QROX_THREADS+=",$threads"; fi
done
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
"${QROX_BIN:-target/release/qrox}" "$1" --generate "$d/input.ids" >"$tmp/out" 2>"$tmp/trace" || {
    tail "$tmp/trace" >&2
    exit 1
}
awk -v expected="$expected" -F'[ =]' '
    /^layer=39 / { err[++n]=$4 }
    /^replay_layers=/ { range=$2 }
    /^seq=0 / {
        gsub(/[][]/, "", $4)
        print range,err[++m],$4,($4==expected?"match":"miss")
    }
    END { if (!n || n!=m) exit 1 }
' "$tmp/trace" "$tmp/out"
