#!/usr/bin/env bash
# Reproduce a greedy mismatch without feeding candidate tokens to the draft.
set -euo pipefail
if [[ $# != 5 || ! $4 =~ ^[1-9][0-9]*$ ]]; then
    echo "usage: $0 model prompt.ids greedy.ids one_based_step new_directory" >&2
    exit 2
fi
: "${LLAMA_RESIDUAL:?build benches/llama-residual.c first}"
bin=${QROX_BIN:-target/release/qrox}
umask 077
d=$5
mkdir "$d"
awk -v step="$4" -v meta="$d/meta" '
    NF {
        if (++lines > 2) exit 2
        for (i=1;i<=NF;i++) if ($i !~ /^[0-9]+$/) exit 2
        if (lines==1) { prompt=NF; printf "%s",$1; for(i=2;i<=NF;i++) printf " %s",$i }
        else {
            if (step>NF || prompt+step-1>120) exit 2
            for(i=1;i<step;i++) printf " %s",$i
            print ""
            print prompt, $step >meta
        }
    }
    END { if (lines!=2) exit 2 }
' "$2" "$3" >"$d/input.ids"
read -r prompt expected <"$d/meta"
rows=$((prompt+$4-1))
# Use the same prefill boundary on both sides. Leave unset to reproduce the
# original all-at-once qrox diagnostic.
case ${QROX_REPLAY_PREFILL:-} in
    auto|"$prompt") export QROX_REPLAY_PREFILL=$prompt ;;
    "") unset QROX_REPLAY_PREFILL ;;
    *) echo "replay prefill must match the prompt" >&2; exit 2 ;;
esac
export QROX_THREADS=${QROX_THREADS:-4} QROX_QSA_FLASH_INPUTS=1 QROX_PREFILL120=1
export QROX_PREDICT=1 QROX_MMAP_Q8=1
unset QROX_ISOLATE_LAYERS QROX_REPLAY_INJECT QROX_REPLAY_LAYERS
kinds=(cumulative isolated)
if [[ -n ${QROX_REPLAY_PREFILL:-} && $rows -gt $prompt ]]; then
    kinds+=(prompt decode)
fi
QROX_REFERENCE_PREFILL=$prompt QROX_REFERENCE_FLASH=auto QROX_ISOLATE_LAYERS=1 \
    "$LLAMA_RESIDUAL" "$1" "$d/all.bin" 0 <"$d/input.ids" >"$d/reference" 2>"$d/capture.log"
grep "^best=$expected " "$d/reference" || { echo "standard greedy mismatch" >&2; exit 1; }
# Each layer emits one 8192-float residual per position.
for ((i=1;i<=40;i++)); do
    dd if="$d/all.bin" bs=32768 skip=$((rows*i-1)) count=1 2>>"$d/capture.log"
done >"$d/last.bin"
for mode in 00 10 11; do
    export QROX_Q8_EVEN=${mode:0:1} QROX_Q8_DIRECT=${mode:1:1}
    for kind in "${kinds[@]}"; do
        (
            export QROX_REFERENCE="$d/last.bin"
            if [[ $kind != cumulative ]]; then
                export QROX_ISOLATE_LAYERS=1 QROX_REFERENCE="$d/all.bin"
                if [[ $kind != isolated ]]; then export QROX_REPLAY_INJECT=$kind; fi
            fi
            "$bin" "$1" --generate "$d/input.ids"
        ) >"$d/$mode-$kind.out" 2>"$d/$mode-$kind.trace"
        if [[ $kind != cumulative && -n ${QROX_REPLAY_PREFILL:-} ]]; then
            awk -F'[ =]' -v steps="$4" -v prompt="$prompt" '
                /^residual_rows=/ {
                    if ($4 != n%40 || (n>=40 && $2!=1) ||
                        (n<39 && $2!=prompt) || (n==39 && $2!=1 && $2!=prompt)) exit 1
                    n++
                }
                /^layer=/ { if ($2!=last++) exit 1 }
                END { if (n!=40*steps || last!=40) exit 1 }
            ' "$d/$mode-$kind.trace" || { echo "incomplete sequential replay" >&2; exit 1; }
        fi
        printf '%s %s ' "$mode" "$kind"
        grep '^layer=39 ' "$d/$mode-$kind.trace"
        grep '^seq=0 ' "$d/$mode-$kind.out"
    done
    if [[ ${QROX_TRACE_SCALAR_ROUTES:-0} == 1 && -n ${QROX_REPLAY_PREFILL:-} && $rows -gt $prompt ]]; then
        awk -f "$(dirname "$0")/mtp_route_delta.awk" "$d/$mode-cumulative.trace" "$d/$mode-isolated.trace"
    fi
done
