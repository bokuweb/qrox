#!/usr/bin/env bash
# Compare eager vs deferred MTP context on a public copy task and a
# partial last panel that needs the neural fallback. Never print tokens.
set -euo pipefail
model=${1:?first Qwen4 UD-Q6_K shard}
p=profiles/m1-qwen4
t=${QROX_THREADS:-4}
[[ $t =~ ^[1-9][0-9]*$ ]]
export QROX_THREADS=$t,$t,$t,$t
export QROX_MMAP_Q8=1 QROX_QSA_FLASH_INPUTS=1 QROX_MTP="$model" QROX_MTP_COARSE=2
export QROX_MTP_DRAFT=2 QROX_DRAFT_TRACE=1 QROX_MTP_END=1 QROX_MTP_PREFIX_PCT=95
export QROX_MTP_KEEP_PCT=80 QROX_MTP_SPLIT=1 QROX_MTP_GROUP_SPLIT=4
export QROX_MTP_COPY_MIN=1 QROX_MTP_COPY_WIDE=1 QROX_MTP_PLAN_FIRST=1
export QROX_MTP_DEFER_PLAN=0,1,1,0 QROX_LIVE_MIX=1 QROX_LIVE_COLUMNS=1
export QROX_LIVE_GDN=1 QROX_LIVE_QSA=1 QROX_LIVE_PLE=1 QROX_BORROW_PAIR=1
export QROX_FUSE_GATE2=1 QROX_GDN_PREFIX=1
umask 077
dir=$(mktemp -d)
trap 'rm -rf "$dir"' EXIT
log=$dir/log
export QROX_EXPECT_IDS=$dir/ref
for n in 9 64; do
    export QROX_PREDICT=$n
    awk -v n="$n" '{for(i=1;i<=NF && c<n;i++) {print $i; c++}}' "$p/variable-q6-greedy.ids" >"$dir/ref"
    "${QROX_BIN:-target/release/qrox}" "$model" --generate "$p/variable.ids" >"$log"
    bash benches/check_greedy.sh "$log"
    awk -v n="$n" '
    BEGIN { FS="[ =]+" }
    /^mtp_unneeded_context=/ { skipped=$2 }
    /^mtp_copy_min=/ { copied=$(NF-2); accepted=$NF }
    /^mtp_plan_first=/ { direct=$4 }
    /^mtp_calls=/ { calls=$2; context=$(NF-2) }
    /^usage=decode / { major=$6 }
    /^threads=/ { first=$10; total=$14; speed=$16 }
    /^seq=0 ids=/ {
        if (++i==1) ref=$0
        b=i==2 || i==3
        if ($0!=ref || direct+0<1 || calls=="" || speed+0<=0) exit 1
        if (n==9 && (calls<1 || skipped || context+0<=0)) exit 1
        if (n==64 && (direct!=11 || copied!=52 || accepted!=52 || calls!=0 || (b ? (skipped<97 || context+0!=0) : (skipped || context+0<=0)))) exit 1
        print n,b?"deferred":"eager","direct=" direct,"calls=" calls,"skipped=" skipped+0,"context_ms=" context,"first_ms=" first,"total_ms=" total,"tok/s=" speed,"major=" major
        copied=accepted=calls=context=skipped=major=first=total=speed=direct=""
    }
    END { if (i!=4) exit 1 }
    ' "$log"
done
