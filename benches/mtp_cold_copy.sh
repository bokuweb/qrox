#!/usr/bin/env bash
# One warmup, three rotations of A serial, B pause, C pause with verified history.
set -euo pipefail
model=${1:?first Q6 shard}
prompt=${2:?prompt token IDs}
export QROX_EXPECT_IDS=${3:?reference output IDs}
t=${QROX_THREADS:-4}
[[ $t =~ ^[1-9][0-9]*$ ]]
export QROX_PREDICT=$(awk '{n+=NF}END{print n+0}' "$QROX_EXPECT_IDS")
((QROX_PREDICT >= 6))
export QROX_THREADS=$t,$t,$t,$t,$t,$t,$t,$t,$t,$t
export QROX_QSA_FLASH_INPUTS=1 QROX_MMAP_Q8=1 QROX_MTP="$model"
export QROX_MTP_COARSE=2 QROX_MTP_COARSE_ROWS=32768
export QROX_MTP_DRAFT=5,0,5,5,5,5,0,5,0,5 QROX_MTP_PREFIX_PCT=95,0,95,95,95,95,0,95,0,95
export QROX_MTP_KEEP_PCT=80,0,80,80,80,80,0,80,0,80 QROX_MTP_DRAFT_RUN=1,0,1,1,1,1,0,1,0,1
export QROX_MTP_WEAK_HISTORY=$QROX_MTP_DRAFT_RUN QROX_MTP_COLD_PAUSE=$QROX_MTP_DRAFT_RUN
export QROX_MTP_COLD_COPY=0,0,0,1,0,1,0,1,0,0
# Base comparison uses B weak history only and C weak history with pause.
base=${QROX_COLD_BASE:-0}
[[ $base == 0 || $base == 1 ]]
if [[ $base == 1 ]]; then
    export QROX_MTP_COLD_PAUSE=$QROX_MTP_COLD_COPY QROX_MTP_COLD_COPY=0
fi
export QROX_MTP_SPLIT=1 QROX_MTP_GROUP_SPLIT=4 QROX_MTP_END=1 QROX_MTP_REJECT_HEAD=0 QROX_DRAFT_TRACE=1
for opt in LIVE_GDN LIVE_QSA LIVE_MIX LIVE_COLUMNS LIVE_ROUTER LIVE_PLE GDN_PREFIX BORROW_PAIR FUSE_GATE2 MTP_TRIM_INPUTS; do
    export "QROX_$opt=$QROX_MTP_DRAFT_RUN"
done
log=$(mktemp)
trap 'rm -f "$log"' EXIT
"${CARGO_TARGET_DIR:-target}/release/qrox" "$model" --generate "$prompt" >"$log"
bash benches/check_greedy.sh "$log"
awk -v base="$base" '
BEGIN { FS="[ =]+" }
/^mtp_draft=/ { draft=$2 }
/^mtp_weak_history=/ { weak=$2 }
/^mtp_cold_pause=/ { pause=$2 }
/^mtp_cold_copy=/ { copy=$2 }
/^mtp_cold_pauses=/ { rests=$2 }
/^mtp_plan_first=/ { direct=$4 }
/^mtp_copy_min=/ { copied=$(NF-2); hits=$NF }
/^usage=decode / { major=$6 }
/^mtp_calls=/ { calls=$2; context=$(NF-2); cost=$NF }
/^mtp_depth=/ { verified+=$4; accepted+=$8 }
/^mtp_committed=/ { committed=$2; target=$6; logits=$8; recovery=$10 }
/^threads=/ { for (j=1;j<NF;j++) if ($j=="per_seq_tps") tps=$(j+1) }
/^seq=0 ids=/ {
    if (++i==1) ref=$0
    mode=substr("BABCBCACAB",i,1)
    active=mode=="A"?"false":"true"
    if ($0!=ref || tps<=0 || major=="" || draft=="" || draft!=(mode=="A"?0:5) ||
        pause!=(base && mode=="B"?"false":active) || weak!=active || copy!=(!base && mode=="C"?"true":"false")) exit 1
    if (mode!="A" && ((pause=="true" && rests=="") || calls<=0 || verified+accepted!=committed)) exit 1
    if (!base && mode=="C" && (hits=="" || direct=="" || hits+0>copied+0 || copied>direct*5 || hits>accepted)) exit 1
    if (i>1) print mode,"tok/s=" tps,"major=" major,"rests=" rests+0,"drafts=" calls+0,"verified=" verified+0,"accepted=" accepted+0,"direct=" direct+0,"copied=" copied+0,"hits=" hits+0,"context_ms=" context+0,"draft_ms=" cost+0,"target_ms=" target+0,"logits_ms=" logits+0,"recovery_ms=" recovery+0
    draft=weak=pause=copy=rests=direct=copied=hits=major=calls=context=cost=tps=""
    committed=verified=accepted=target=logits=recovery=0
}
END { if (i!=10) exit 1 }
' "$log"
