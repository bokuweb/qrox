#!/usr/bin/env bash
# Run from the repository root in a clean shell. Default: warmup + ABC/BCA/CAB.
# QROX_COMPARE_RUN=1: warm both variants then ABBA/ABBA.
set -euo pipefail
case ${1:?story or variable} in
    story) export QROX_PREDICT=80 QROX_Q8_EVEN=1; ref=story-q6-greedy80 ;;
    variable) export QROX_PREDICT=64; unset QROX_Q8_EVEN; ref=variable-q6-greedy ;;
    *) exit 2 ;;
esac
dir=profiles/m1-qwen4
export QROX_MTP_PREFIX_PCT=95,95,85,65,85,65,95,65,95,85
export QROX_MTP_KEEP_PCT=80,80,80,55,80,55,80,55,80,80
export QROX_MTP_DRAFT_RUN=0,0,0,0,0,0,0,0,0,0
if [[ ${QROX_COMPARE_RUN:-0} == 1 ]]; then
    export QROX_MTP_PREFIX_PCT=95,95,95,95,95,95,95,95,95,95
    export QROX_MTP_KEEP_PCT=80,80,80,80,80,80,80,80,80,80
    export QROX_MTP_DRAFT_RUN=0,1,0,1,1,0,0,1,1,0
fi
if [[ ${2:-} == --read ]]; then
    log=${3:?saved log}
else
    model=${2:?first Q6 shard}
    t=${QROX_THREADS:-32}
    [[ $t =~ ^[1-9][0-9]*$ ]] || exit 2
    export QROX_THREADS=$t,$t,$t,$t,$t,$t,$t,$t,$t,$t
    export QROX_QSA_FLASH_INPUTS=1 QROX_MMAP_Q8=1 QROX_MTP="$model"
    export QROX_MTP_COARSE=2 QROX_MTP_COARSE_ROWS=32768 QROX_MTP_DRAFT=5
    export QROX_MTP_SPLIT=1 QROX_MTP_GROUP_SPLIT=4 QROX_MTP_END=1
    export QROX_MTP_REJECT_HEAD=0 QROX_DRAFT_TRACE=1 QROX_MTP_SHADOW=0
    log=$(mktemp)
    trap 'rm -f "$log"' EXIT
    "${QROX_BIN:-target/release/qrox}" "$model" --generate "$dir/$1.ids" >"$log"
fi
awk -v run="$QROX_MTP_DRAFT_RUN" -v count="$QROX_PREDICT" -v prefix="$QROX_MTP_PREFIX_PCT" -v keep="$QROX_MTP_KEEP_PCT" '
function fail(msg) { print "round " r ": " msg > "/dev/stderr"; bad=1; exit 1 }
function field(key, i) {
    for (i=1;i<=NF;i++) if (index($i,key "=")==1) return substr($i,length(key)+2)
    fail("missing " key)
}
BEGIN {
    split(run,u,","); split(prefix,p,","); split(keep,k,",")
    print "round policy calls scored accepted proposed rejects proposal_ms target_ms logits_ms recovery_ms major cpu_ms decode_ms tok/s"
}
NR==FNR { for(i=1;i<=NF;i++) ref[++n]=$i; next }
/^mtp_prefix_pct=/ {
    r++
    if (r!=done+1 || field("mtp_prefix_pct")!=p[r]) fail("unexpected schedule")
    a=b=c=d=e=f=g=h=checks=enabled=0
}
/^mtp_draft_run=true$/ { enabled=1 }
/^mtp_keep_pct=/ { if(field("mtp_keep_pct")!=k[r]) fail("keep"); checks++ }
/^usage=decode / { major=field("major"); cpu=field("cpu_ms"); checks++ }
/^mtp_calls=/ { calls=field("mtp_calls"); checks++ }
/^mtp_outcome=/ {
    a+=field("accepted"); b+=field("proposed"); c+=field("calls")
    if (field("mtp_outcome")=="reject") d+=field("calls")
    e+=field("proposal_ms"); f+=field("target_ms"); g+=field("logits_ms"); h+=field("recovery_ms")
}
/^threads=/ { ms=field("decode_ms"); rate=field("per_seq_tps"); checks++ }
/^seq=0 ids=/ {
    sub(/^seq=0 ids=\[/,""); sub(/\]$/,"")
    if (n!=count || split($0,ids,/, */)!=n) fail("length")
    for(i=1;i<=n;i++) if(ids[i]!=ref[i]) fail("token " i)
    checks++
}
/^mtp_coarse_columns=/ {
    if (enabled!=u[r] || checks!=5 || c!=calls || r!=done+1) fail("incomplete")
    if (a+calls!=count-1 || b<a || field("mtp_coarse_columns")<b) fail("accounting")
    print r,p[r] "/" k[r] (enabled?"+run":""),calls,field("mtp_coarse_columns"),a,b,d,e,f,g,h,major,cpu,ms,rate
    done=r
}
END { if (!bad && (r!=10 || done!=10)) fail("truncated") }
' "$dir/$ref.ids" "$log"
