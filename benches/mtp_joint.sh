#!/usr/bin/env bash
# Compare prefix + cluster with separate and joint top-K, then the full vocabulary.
set -euo pipefail
umask 077
model=${1:?first GGUF shard}
prompt=${2:?prompt IDs}
export QROX_EXPECT_IDS=${3:?reference IDs}
export QROX_PREDICT=$(awk '{n+=NF} END{print n+0}' "$QROX_EXPECT_IDS")
((QROX_PREDICT >= 2))
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
threads=${QROX_THREADS:-4}
[[ $threads =~ ^[1-9][0-9]*$ ]]
export QROX_QSA_FLASH_INPUTS=1 QROX_MMAP_Q8=1 QROX_MTP="$model" QROX_MTP_COARSE=2
export QROX_MTP_DRAFT=2 QROX_MTP_PREFIX_PCT=95 QROX_MTP_KEEP_PCT=80
export QROX_MTP_SPLIT=1 QROX_MTP_GROUP_SPLIT=4 QROX_MTP_END=1 QROX_MTP_REJECT_HEAD=0
export QROX_MTP_ADAPT_ROWS=0 QROX_MTP_SHADOW=0
# Warm up A. Reverse order in each pair of triples.
buffers=0 history=0 flex=0 japanese=0 novel=0 cutoff=0 joint_ffn=0
export QROX_MTP_NOVEL_FLOOR=0 QROX_MTP_SECOND_PCT=0 QROX_MTP_BIAS=0
export QROX_MTP_JAPANESE=0 QROX_MTP_AUTO_JAPANESE=0 QROX_MTP_COMPACT_TAIL=0 QROX_MTP_JOINT_FFN=0
case ${QROX_JOINT_MODE:-scan} in
    scan) floor=0 ;;
    live-japanese|live-second|live-bias|live-compact|live-floor|live-ffn)
        floor=0 japanese=4
        if [[ $QROX_JOINT_MODE == live-second ]]; then
            japanese=5
            export QROX_MTP_SECOND_PCT=''
        elif [[ $QROX_JOINT_MODE == live-bias ]]; then
            japanese=6
            export QROX_MTP_BIAS=''
        elif [[ $QROX_JOINT_MODE != live-japanese ]]; then
            # Warm both policies before the measured A B B A rounds.
            japanese=7
            export QROX_MTP_STACK_PAIR=1 QROX_MTP_COMPACT_TAIL='' QROX_MTP_FIRST_PCT='' QROX_MTP_JOINT_FFN=''
            if [[ $QROX_JOINT_MODE == live-ffn ]]; then joint_ffn=1; fi
            if [[ $QROX_JOINT_MODE == live-floor ]]; then cutoff=20; fi
        fi
        export QROX_MTP_JAPANESE='' QROX_MTP_AUTO_JAPANESE=''
        export QROX_MTP_DRAFT=5 QROX_MTP_DRAFT_RUN=1 QROX_MTP_LIVE_RUN=1
        export QROX_PROFILE_MTP_EXPERTS=1 QROX_DRAFT_TRACE=1 ;;
    japanese|japanese-joint|japanese-auto)
        floor=0 japanese=1
        if [[ $QROX_JOINT_MODE == japanese-joint ]]; then japanese=2; fi
        if [[ $QROX_JOINT_MODE == japanese-auto ]]; then
            japanese=3
            export QROX_MTP_AUTO_JAPANESE=''
        fi
        export QROX_MTP_JAPANESE='' QROX_MTP_DRAFT_RUN=0 QROX_MTP_LIVE_RUN=0
        export QROX_DRAFT_TRACE=1 ;;
    buffers)
        buffers=1 floor=0
        export QROX_MTP_DRAFT=5 QROX_MTP_DRAFT_RUN=1 QROX_MTP_LIVE_RUN=1
        export QROX_DRAFT_TRACE=1 QROX_MTP_FIRST_PCT=0 QROX_MTP_PAIR_BANDS=0
        export QROX_PROFILE_MTP_EXPERTS=1 QROX_PROFILE_GDN_PAIR=1
        export QROX_REUSE_OUTPUTS='' QROX_TILE_SUM='' ;;
    floor|live-floor|live-history|live-flex|live-novel)
        floor=1
        export QROX_DRAFT_TRACE=1 QROX_MTP_FIRST_PCT='' QROX_MTP_PAIR_BANDS=''
        if [[ $QROX_JOINT_MODE == live-flex ]]; then
            flex=1
            export QROX_MTP_FLEX='' QROX_MTP_WEAK_HISTORY=0 QROX_PROFILE_MTP_EXPERTS=1
        elif [[ $QROX_JOINT_MODE == live-novel ]]; then
            novel=1
            export QROX_MTP_NOVEL_FLOOR='' QROX_MTP_WEAK_HISTORY=0 QROX_MTP_FLEX=0
            export QROX_PROFILE_MTP_EXPERTS=1
        elif [[ $QROX_JOINT_MODE == live-history ]]; then
            history=1
            export QROX_MTP_WEAK_HISTORY=''
        fi
        if [[ $QROX_JOINT_MODE == live-* ]]; then
            export QROX_MTP_DRAFT=5 QROX_MTP_DRAFT_RUN=1 QROX_MTP_LIVE_RUN=1
        else
            export QROX_MTP_DRAFT_RUN=0 QROX_MTP_LIVE_RUN=0
        fi ;;
    *) exit 2 ;;
esac
order=(A A B C C B A C A B B A C)
if ((japanese == 6)); then order=(A A B B A B A A B); fi
if ((japanese == 7)); then order=(A B A B B A); fi
export QROX_THREADS='' QROX_MTP_COARSE_ROWS='' QROX_MTP_CLUSTER='' QROX_MTP_JOINT_SCAN=''
for mode in "${order[@]}"; do
    case "$mode" in
        A) rows=32768 cluster=1 joint=0 ;;
        B) rows=32768 cluster=1 joint=1 ;;
        C) rows=248320 cluster=0 joint=0 ;;
    esac
    sep=${QROX_THREADS:+,}
    if ((japanese)); then
        joint=$((japanese - 1)) kana=0
        if [[ $mode != A ]]; then rows=8192; fi
        if [[ $mode == C ]]; then kana=1; fi
        if ((japanese == 7)); then
            joint=0 cluster=0 kana=1 rows=32768
            compact=0 pct=0 ffn=0
            if [[ $mode == B ]]; then
                if ((cutoff)); then pct=$cutoff
                elif ((joint_ffn)); then ffn=1
                else compact=1
                fi
            fi
            QROX_MTP_FIRST_PCT+=$sep$pct
            QROX_MTP_JOINT_FFN+=$sep$ffn
            QROX_MTP_COMPACT_TAIL+=$sep$compact
            QROX_MTP_AUTO_JAPANESE+=$sep$kana
        elif ((japanese == 6)); then
            joint=0 cluster=0 kana=1 rows=32768
            bias=0
            if [[ $mode == B ]]; then bias=1; fi
            QROX_MTP_BIAS+=$sep$bias
            QROX_MTP_AUTO_JAPANESE+=$sep$kana
        elif ((japanese == 5)); then
            joint=0 cluster=0 kana=1 rows=32768
            second=0
            if [[ $mode == B ]]; then second=70; fi
            if [[ $mode == C ]]; then second=50; fi
            QROX_MTP_SECOND_PCT+=$sep$second
            QROX_MTP_AUTO_JAPANESE+=$sep$kana
        elif ((japanese == 4)); then
            joint=0 cluster=0 kana=1
            if [[ $mode == A ]]; then kana=0; fi
            if [[ $mode == B ]]; then rows=32768; fi
            QROX_MTP_AUTO_JAPANESE+=$sep$kana
        elif ((japanese == 3)); then
            joint=1 cluster=0 rows=8192 kana=0 auto=0
            if [[ $mode == B ]]; then kana=1; fi
            if [[ $mode == C ]]; then auto=1; fi
            QROX_MTP_AUTO_JAPANESE+=$sep$auto
        fi
        QROX_MTP_JAPANESE+=$sep$kana
    elif ((buffers)); then
        rows=32768 cluster=1 joint=1
        reuse=0 tile=0
        if [[ $mode != A ]]; then reuse=1; fi
        if [[ $mode == C ]]; then tile=1; fi
        QROX_REUSE_OUTPUTS+=$sep$reuse
        QROX_TILE_SUM+=$sep$tile
    elif ((floor)); then
        rows=32768 cluster=1 joint=1
        pct=0 bands=0
        if [[ $mode == B ]]; then pct=50; fi
        if [[ $mode == C ]]; then bands=1; fi
        if ((flex)); then
            cluster=0 joint=0
            QROX_MTP_FLEX+=$sep$bands
            bands=0
        elif ((novel)); then
            cluster=0 joint=0
            QROX_MTP_NOVEL_FLOOR+=$sep$bands
            bands=0
        elif ((history)); then
            cluster=0 joint=0
            QROX_MTP_WEAK_HISTORY+=$sep$bands
            bands=0
        fi
        QROX_MTP_FIRST_PCT+=$sep$pct
        QROX_MTP_PAIR_BANDS+=$sep$bands
    fi
    QROX_THREADS+=$sep$threads
    QROX_MTP_COARSE_ROWS+=$sep$rows
    QROX_MTP_CLUSTER+=$sep$cluster
    QROX_MTP_JOINT_SCAN+=$sep$joint
done
"${CARGO_TARGET_DIR:-target}/release/qrox" "$model" --generate "$prompt" >"$work/run"
bash benches/check_greedy.sh "$work/run"
if ((buffers)); then
    awk -v order="${order[*]}" -f benches/mtp_buffers.awk "$work/run"
    exit
fi
awk -v joint_ffn="$joint_ffn" -v cutoff="$cutoff" -v novel="$novel" -v japanese="$japanese" -v flex="$flex" -v history="$history" -v test_floor="$floor" -v cap="$QROX_MTP_DRAFT" -v order="${order[*]}" '
BEGIN { n=split(order, modes, " "); FS="[ =]+" }
/^mtp_joint_ffn=true$/ { ffn=1 }
/^mtp_compact_tail=true$/ { compact=1 }
/^mtp_bias_updates=/ { updates=$2 }
/^mtp_second_pct=/ { second=$2 }
/^mtp_prefix_pct=/ { extend=$2 }
/^mtp_keep_pct=/ { keep=$2 }
/^mtp_coarse_columns=/ && japanese>=5 {
    if (!pending || $2+0<expected_calls) exit 1
    if (i>(japanese==7?2:1)) print result, "scored=" $2
    pending=0
}
/^mtp_live_run=/ { live=$2 }
/^mtp_draft=/ { draft=$2 }
/^mtp_draft_run=/ { run=$2 }
/^mtp_flex=true$/ { active=1 }
/^mtp_routes=/ && cutoff {
    if ($7!="row_bytes" || $8<=0 || (route_count && row_bytes!=$8)) exit 1
    row_bytes=$8
    route_count++
}
/^mtp_expert_traffic_calls=/ { expert_calls=$2; unique=$4; discarded=$8 }
/^mtp_first_pct=/ { pct=$2 }
/^mtp_novel_floor=/ { novelty=$2 }
/^mtp_weak_history=/ { weak=$2 }
/^mtp_pair_bands=/ { bands=$2 }
/^mtp_first_bypassed=/ { skipped=$2 }
/^mtp_bypass_proposal_ms=/ { scalar=$4; proposal=$2 }
/^mtp_depth=/ {
    for (j=1;j<NF;j++) {
        if ($j=="calls") verified+=$(j+1)
        if ($j=="target_ms") target+=$(j+1)
        if ($j=="proposal_ms") proposal+=$(j+1)
        if ($j=="recovery_ms") recovery+=$(j+1)
        if ($j=="logits_ms") logits+=$(j+1)
    }
}
/^mtp_first_score=/ && (test_floor || japanese) {
    if ($4!~/^[01]$/ || $6!~/^[01]$/ || $8<1 || $8>cap+1 || (($4 || !$6) && $8!=1)) exit 1
    traced++
    bypass+=$4
    lost+=$4*$6
    misses+=(!$4 && !$6)
    accepted+=$8-1
}
/^mtp_joint_scan=/ { joint=$2 }
/^mtp_auto_japanese=/ { automatic=$2 }
/^mtp_japanese_rows=/ { kana=$2 }
/^mtp_cluster=/ { cluster=$2 }
/^mtp_coarse_prefix_rows=/ { prefix=$2 }
/^usage=decode / { faults=$6 }
/^mtp_head_rows=/ { rows=$2; head=$4 }
/^mtp_committed=/ { committed=$2 }
/^mtp_calls=/ { calls=$2; for (j=1;j<NF;j++) if ($j=="mtp_draft_ms") draft_ms=$(j+1); acceptance=$0; sub(/ mtp_context_ms=.*/, "", acceptance) }
/^threads=/ { for (j=1;j<NF;j++) { if ($j=="per_seq_tps") tps=$(j+1); if ($j=="predicted") predicted=$(j+1) } }
/^seq=0 ids=/ {
    mode=modes[++i]
    if (i==1) { ref=$0; base=acceptance; base_rows=rows }
    if ($0!=ref || head<=0 || tps<=0 || calls<=0 || faults=="") exit 1
    extra=""
    if (japanese) {
        if (japanese>=5) {
            if (joint!="false" || cluster!="false" || prefix!=32768 || kana<=0 || automatic!="true" ||
                draft!=5 || run!="true" || live!="true" || traced!=calls || pending ||
                expert_calls!=verified || verified+bypass!=calls || unique<=0 || discarded+0>unique+0 ||
                compact+0!=(japanese==7 && !cutoff && !joint_ffn && mode=="B") ||
                ffn+0!=(joint_ffn && mode=="B") ||
                (joint_ffn && (rows!=base_rows || acceptance!=base)) ||
                (japanese==7 && (pct=="" || pct!=(mode=="B"?cutoff:0))) ||
                (!cutoff && bypass) ||
                second+0!=(japanese>=6?0:(mode=="B"?70:(mode=="C"?50:0))) ||
                updates+0!=(japanese==6 && mode=="B"?calls+0:0) || extend!=95 || keep!=80) exit 1
        } else if (japanese==4) {
            if (joint!="false" || cluster!="false" || prefix!=(mode=="C"?8192:32768) ||
                (kana+0>0)!=(mode!="A") || (automatic=="true")!=(mode!="A") ||
                draft!=5 || run!="true" || live!="true" || traced!=calls ||
                expert_calls!=calls || verified!=calls || unique<=0 || discarded+0>unique+0) exit 1
        } else if (japanese==3) {
            if (joint!="true" || cluster!="false" || prefix!=8192 ||
                (kana+0>0)!=(mode!="A") || (automatic=="true")!=(mode=="C") ||
                draft!=2 || traced!=calls) exit 1
        } else if (joint!=(japanese==2?"true":"false") || cluster!=(mode=="C"?"false":"true") ||
            prefix!=(mode=="A"?32768:8192) || (kana+0>0)!=(mode=="C") ||
            draft!=2 || traced!=calls) exit 1
        extra="japanese=" (kana+0) " accepted=" accepted " target_ms=" target " proposal_ms=" proposal
        if (japanese>=5) {
            # The final scalar decode, if present, is outside mtp_calls.
            scalar_tail=predicted-1-committed-bypass
            if (committed!=verified+accepted || scalar_tail<0 || scalar_tail>1 || draft_ms<=0) exit 1
            if (cutoff) {
                if (skipped=="" || skipped!=bypass || scalar=="" || (bypass && scalar<=0)) exit 1
                if (route_count!=verified) exit 1
                # expert_bytes excludes scalar steps, including any terminal singleton.
                total=unique+(bypass+scalar_tail)*row_bytes
                extra=extra " decode_expert_bytes=" sprintf("%.0f",total)
                extra=extra " bypass=" bypass " lost=" lost " scalar_ms=" scalar " verified=" verified
            }
            extra=extra " recovery_ms=" recovery " logits_ms=" logits " draft_ms=" draft_ms " base_calls=" (calls+scalar_tail)
        }
        if (japanese==6) extra=extra " bias_updates=" (updates+0)
        predicted=committed=draft_ms=ffn=compact=updates=second=extend=keep=kana=automatic=""
    } else if (test_floor) {
        want=(history || flex || novel)?"false":"true"
        if (joint!=want || cluster!=want || prefix!=32768 || draft!=cap) exit 1
        if (flex && !verified && expert_calls=="") expert_calls=unique=discarded=0
        if (flex && (active+0!=(mode=="C") || weak!="false" || expert_calls!=verified+0 ||
            (verified>0 && unique<=0) || discarded+0>unique+0)) exit 1
        if (novel && (novelty!=(mode=="C"?"true":"false") || weak!="false")) exit 1
        if (history && weak!=(mode=="C"?"true":"false")) exit 1
        if ((cap==5 && (run!="true" || live!="true")) || (cap==2 && (run=="true" || live=="true"))) exit 1
        if (pct=="" || pct!=(mode=="B"?50:0) || bands!=(!novel && !flex && mode=="C"?"true":"false")) exit 1
        if (traced!=calls || skipped=="" || skipped!=bypass+0 || scalar=="" || verified+bypass!=calls ||
            (verified>0 && target<=0) || (bypass>0 && scalar<=0)) {
            print "bad MTP trace", mode, calls, traced, verified+0, skipped, bypass+0, scalar, target+0 > "/dev/stderr"
            exit 1
        }
        extra="bypass=" skipped " lost=" lost " misses=" misses " accepted=" accepted " target_ms=" target " scalar_ms=" scalar " proposal_ms=" proposal " recovery_ms=" recovery " logits_ms=" logits
    } else {
        if (mode!="C" && (base!=acceptance || base_rows!=rows)) exit 1
        if (joint!=(mode=="B"?"true":"false") || cluster!=(mode=="C"?"false":"true")) exit 1
        if (prefix!=(mode=="C"?248320:32768)) exit 1
    }
    if (flex || novel || japanese>=4) extra=extra " expert_bytes=" unique " discarded_bytes=" discarded
    result=mode " rows=" rows " head_ms=" head " calls=" calls " major=" faults " tok/s=" tps " " extra
    if (japanese>=5) { pending=1; expected_calls=calls }
    else if (i>1) print result
    route_count=verified=traced=bypass=lost=misses=accepted=target=proposal=logits=recovery=0; weak=""
    novelty=active=expert_calls=unique=discarded=""
    draft=run=pct=bands=skipped=scalar=""
    joint=cluster=prefix=rows=head=calls=faults=tps=acceptance=""
}
END { if (i!=n || pending) exit 1 }
' "$work/run"
