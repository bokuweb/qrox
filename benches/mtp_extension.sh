#!/usr/bin/env bash
# Run from the repository root in a clean shell. Default: warmup + ABC/BCA/CAB.
# QROX_COMPARE_RUN=1 or live: warm both variants then ABBA/ABBA.
# live-keep: hold extension at 95%, compare retention at 80% and 40% (ABBA/ABBA).
# live-pause: hold 95/80 and DRAFT_RUN fixed, toggle TAIL_PAUSE.
# live-depth: compare all three thresholds with live kernels enabled.
set -euo pipefail
case ${1:?story or variable} in
    story) export QROX_PREDICT=80 QROX_Q8_EVEN=1; ref=story-q6-greedy80 ;;
    variable) export QROX_PREDICT=64; unset QROX_Q8_EVEN; ref=variable-q6-greedy ;;
    *) exit 2 ;;
esac
dir=profiles/m1-qwen4
reference=$dir/$ref.ids
mode=${QROX_COMPARE_RUN:-0}
schedule=0,1,0,1,1,0,0,1,1,0
case $mode in 0|1|live|live-depth|live-keep|live-pause) ;; *) exit 2 ;; esac
export QROX_MTP_PREFIX_PCT=95,95,85,65,85,65,95,65,95,85
export QROX_MTP_KEEP_PCT=80,80,80,55,80,55,80,55,80,80
export QROX_MTP_DRAFT_RUN=0,0,0,0,0,0,0,0,0,0
if [[ $mode == live-pause ]]; then
    export QROX_MTP_TAIL_PAUSE=$schedule
    schedule=1,1,1,1,1,1,1,1,1,1
    export QROX_MTP_DRAFT_RUN=$schedule
    export QROX_MTP_PREFIX_PCT=95,95,95,95,95,95,95,95,95,95
    export QROX_MTP_KEEP_PCT=80,80,80,80,80,80,80,80,80,80
elif [[ $mode == live-keep ]]; then
    schedule=1,1,1,1,1,1,1,1,1,1
    export QROX_MTP_DRAFT_RUN=$schedule
    export QROX_MTP_PREFIX_PCT=95,95,95,95,95,95,95,95,95,95
    export QROX_MTP_KEEP_PCT=80,40,80,40,40,80,80,40,40,80
elif [[ $mode == live-depth ]]; then
    schedule=1,1,1,1,1,1,1,1,1,1
elif [[ $mode != 0 ]]; then
    export QROX_MTP_PREFIX_PCT=95,95,95,95,95,95,95,95,95,95
    export QROX_MTP_KEEP_PCT=80,80,80,80,80,80,80,80,80,80
    export QROX_MTP_DRAFT_RUN=$schedule
    if [[ $mode == live ]]; then
        export QROX_MTP_DRAFT_RUN=1,1,1,1,1,1,1,1,1,1
    fi
fi
if [[ ${2:-} == --read ]]; then
    log=${3:?saved log}
else
    model=${2:?first Q6 shard}
    t=${QROX_THREADS:-32}
    [[ $t =~ ^[1-9][0-9]*$ ]] || exit 2
    tmp=$(mktemp -d)
    trap 'rm -rf "$tmp"' EXIT
    if [[ ${QROX_SYNTHETIC_REFERENCE:-0} == 1 ]]; then
        echo "synthetic input, checking against qrox serial" >&2
        QROX_THREADS=$t QROX_QSA_FLASH_INPUTS=1 QROX_MMAP_Q8=1 QROX_MTP_DRAFT_RUN=0 QROX_MTP_TAIL_PAUSE=0 \
        QROX_MTP_PREFIX_PCT=0 QROX_MTP_KEEP_PCT=0 \
            "${QROX_BIN:-target/release/qrox}" "$model" --generate "$dir/$1.ids" >"$tmp/serial"
        grep "^threads=" "$tmp/serial" >&2
        reference=$tmp/ref
        sed -n "s/^seq=0 ids=\[\(.*\)\]$/\1/p" "$tmp/serial" | tr -d , >"$reference"
        [[ -s $reference ]] || exit 1
    fi
    if [[ $mode == live* ]]; then
        for opt in LIVE_GDN LIVE_QSA LIVE_MIX LIVE_COLUMNS LIVE_ROUTER LIVE_PLE \
                   GDN_PREFIX BORROW_PAIR FUSE_GATE2 MTP_TRIM_INPUTS; do
            export "QROX_$opt=$schedule"
        done
    fi
    export QROX_THREADS=$t,$t,$t,$t,$t,$t,$t,$t,$t,$t
    export QROX_QSA_FLASH_INPUTS=1 QROX_MMAP_Q8=1 QROX_MTP="$model"
    export QROX_MTP_COARSE=2 QROX_MTP_COARSE_ROWS=32768 QROX_MTP_DRAFT=5
    export QROX_MTP_SPLIT=1 QROX_MTP_GROUP_SPLIT=4 QROX_MTP_END=1
    export QROX_MTP_REJECT_HEAD=0 QROX_DRAFT_TRACE=1 QROX_MTP_SHADOW=0
    log=$tmp/trace
    "${QROX_BIN:-target/release/qrox}" "$model" --generate "$dir/$1.ids" >"$log"
fi
awk -v pause_list="${QROX_MTP_TAIL_PAUSE:-0}" -v mode="$mode" -v schedule="$schedule" -v run="$QROX_MTP_DRAFT_RUN" -v count="$QROX_PREDICT" -v prefix="$QROX_MTP_PREFIX_PCT" -v keep="$QROX_MTP_KEEP_PCT" '
function fail(msg) { print "round " r ": " msg > "/dev/stderr"; bad=1; exit 1 }
function field(key, i) {
    for (i=1;i<=NF;i++) if (index($i,key "=")==1) return substr($i,length(key)+2)
    fail("missing " key)
}
BEGIN {
    split(pause_list,paused,","); split(schedule,v,","); split(run,u,","); split(prefix,p,","); split(keep,k,",")
    print "round policy calls scored accepted proposed rejects proposal_ms target_ms logits_ms recovery_ms major cpu_ms decode_ms tok/s skipped_inputs serial_tail unused1 unused2 unused3 unused4 unused5"
}
NR==FNR { for(i=1;i<=NF;i++) ref[++n]=$i; next }
/^live_mix=/ { mix=field("live_mix"); router=field("live_router") }
/^ple_parallel=/ { ple=field("live_ple") }
/^mtp_prefix_pct=/ {
    r++
    if (r!=done+1 || field("mtp_prefix_pct")!=p[r]) fail("unexpected schedule")
    a=b=c=d=e=f=g=h=checks=enabled=skipped=has_pause=0
    depth_calls=depth_accepted=depth_proposed=0
    for (j=1;j<=5;j++) unused[j]=0
}
/^mtp_skipped_inputs=/ { skipped=field("mtp_skipped_inputs")+0 }
/^mtp_tail_skips=/ { has_pause=1 }
/^mtp_draft_run=true$/ { enabled=1 }
/^mtp_keep_pct=/ { if(field("mtp_keep_pct")!=k[r]) fail("keep"); checks++ }
/^usage=decode / { major=field("major"); cpu=field("cpu_ms"); checks++ }
/^mtp_committed=/ { committed=field("mtp_committed"); checks++ }
/^mtp_calls=/ { calls=field("mtp_calls"); checks++ }
/^mtp_depth=/ {
    depth=field("mtp_depth"); attempts=field("calls")
    # awk can compare two substr() results lexically (e.g. "9" > "10").
    proposed=field("proposed")+0; accepted=field("accepted")+0
    if (depth !~ /^[1-5]$/ || attempts<1 || proposed!=depth*attempts ||
        accepted<0 || accepted>proposed || field("committed")!=accepted+attempts)
        fail("depth accounting")
    unused[depth]+=proposed-accepted
    depth_calls+=attempts; depth_accepted+=accepted; depth_proposed+=proposed
}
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
    if (mode=="live-pause" && has_pause!=paused[r]+0) fail("tail pause schedule")
    if (enabled!=u[r] || checks!=6 || c!=calls || r!=done+1) fail("incomplete")
    # With one final position left there is no room for a speculative pair.
    tail=count-1-committed
    if (a+calls!=committed || tail<0 || tail>1 || b<a || field("mtp_coarse_columns")<b)
        fail("accounting: calls=" calls " accepted=" a " committed=" committed " proposals=" b " scored=" field("mtp_coarse_columns"))
    if (depth_calls!=calls || depth_accepted!=a || depth_proposed!=b) fail("depth totals")
    if (mode ~ /^live/) {
        want=v[r]?"true":"false"
        if (mix!=want || router!=want || ple!=want || (skipped>0)!=v[r]) fail("live schedule")
        mix=router=ple=""
    }
    print r,p[r] "/" k[r] (enabled?"+run":"") (mode=="live-pause" && has_pause?"+pause":"") (skipped?"+live":""),calls,field("mtp_coarse_columns"),a,b,d,e,f,g,h,major,cpu,ms,rate,skipped,tail,unused[1],unused[2],unused[3],unused[4],unused[5]
    done=r
}
END { if (!bad && (r!=10 || done!=10)) fail("truncated") }
' "$reference" "$log"
