#!/usr/bin/env bash
# Greedy references around ABBA DFlash verification in one process.
set -euo pipefail
model=${1:?first target GGUF shard}
drafter=${2:?DFlash2 model.safetensors}
prompt=${3:?prompt token IDs}
threads=${QROX_THREADS:-32}
export QROX_PREDICT=${QROX_PREDICT:-112}
[[ $threads =~ ^[1-9][0-9]*$ && $QROX_PREDICT =~ ^[1-9][0-9]*$ ]] || exit 2
export QROX_THREADS=$threads,$threads,$threads,$threads,$threads,$threads
export QROX_DFLASH="$drafter" QROX_DFLASH_ENABLE=0,1,1,1,1,0
export QROX_DFLASH_REJECT_HEAD=0,0,1,1,0,0 QROX_DFLASH_BACKOFF=0
export QROX_DRAFT_TRACE=1 QROX_MTP_REJECT_HEAD=0 QROX_DRAFT_TRIM=0
export QROX_TILED_HEAD=1 QROX_HEAD_PANEL6=0 QROX_HEAD_COARSE=0
export QROX_DRAFT_HEAD_COLUMNS=1 QROX_DRAFT_MARGIN=0 QROX_DRAFT_RATE=0
dir=$(mktemp -d)
trap 'rm -rf "$dir"' EXIT
"${QROX_BIN:-target/release/qrox}" "$model" --generate "$prompt" >"$dir/log"
# Do not emit prompts or generated IDs. Keep per-trial sums separate from
# wall time because a short final suffix may use ordinary decoding.
awk -v count="$QROX_PREDICT" '
function fail(msg) {print msg > "/dev/stderr"; bad=1; exit 1}
function val(name,   i,p) {
    for (i=1;i<=NF;i++) {
        split($i,p,"=")
        if (p[1]==name && p[2] ~ /^[0-9]+([.][0-9]+)?$/) return p[2]+0
    }
    fail("missing field " name)
}
/^draft_keep=/ {
    keeps=keeps ":" val("draft_keep")
    calls++
    committed+=val("draft_keep")
    draft+=val("proposal_ms")
    target+=val("target_ms")
    logits+=val("logits_ms")
    recovery+=val("recovery_ms")
}
/^reject_head_calls=/ {seen++; skipped=val("skipped_rows")}
/^trimmed_head_width=6 / {scans=val("calls")}
/^threads=/ {
    if (val("batch")!=1 || val("predicted")!=count) fail("unexpected generation size")
    tps=val("per_seq_tps")
}
/^seq=0 ids=/ {
    if (!trial) ref=$0
    if (ref!=$0 || !tps) fail("reference mismatch or missing speed")
    cut=(trial==2 || trial==3)
    if (trial==1) baseline=keeps
    plain=(trial==0 || trial==5)
    if ((!plain && (!calls || keeps!=baseline)) || (plain && calls)) fail("draft schedule mismatch")
    if (seen!=cut || (cut && scans!=calls)) fail("unexpected verification path")
    printf "trial=%d mode=%s tok_s=%.3f calls=%d committed=%d draft_ms=%.2f target_ms=%.2f logits_ms=%.2f recovery_ms=%.2f skipped_rows=%d\n",trial,(plain?"plain":cut?"reject":"full"),tps,calls,committed,draft,target,logits,recovery,skipped
    trial++
    keeps=""
    seen=scans=skipped=calls=committed=draft=target=logits=recovery=tps=0
}
END {if (!bad && trial!=6) fail("missing trials")}
' "$dir/log"
