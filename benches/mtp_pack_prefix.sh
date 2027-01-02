#!/usr/bin/env bash
# One warmup, then two opposite ABBA blocks. Never print prompt or output IDs.
set -euo pipefail
model=${1:?first GGUF shard with MTP}
prompt=${2:?prompt token IDs}
threads=${QROX_THREADS:-32}
export QROX_PREDICT=${QROX_PREDICT:-80}
[[ $threads =~ ^[1-9][0-9]*$ && $QROX_PREDICT =~ ^[1-9][0-9]*$ ]] || exit 2
umask 077
log=$(mktemp)
trap 'rm -f "$log"' EXIT
export QROX_THREADS=$threads,$threads,$threads,$threads,$threads,$threads,$threads,$threads,$threads
export QROX_MMAP_Q8=1 QROX_MTP="$model" QROX_MTP_COARSE=2 QROX_MTP_DRAFT=2
export QROX_MTP_PREFIX_PCT=95 QROX_MTP_KEEP_PCT=80 QROX_MTP_SPLIT=1 QROX_MTP_GROUP_SPLIT=4
export QROX_MTP_END=1 QROX_PROFILE_GDN_PAIR=1 QROX_PROFILE_MTP_EXPERTS=1 QROX_MTP_REJECT_HEAD=0
export QROX_MTP_COARSE_ROWS=${QROX_MTP_COARSE_ROWS:-32768} QROX_GDN_PREFIX=1
export QROX_LIVE_PLE=1 QROX_BORROW_PAIR=1 QROX_FUSE_GATE2=1 QROX_DRAFT_TRACE=1
export QROX_PREFIX_UNROLL=${QROX_PREFIX_UNROLL:-0}
export QROX_PREFIX_FIXED_SCALES=${QROX_PREFIX_FIXED_SCALES:-0}
[[ $QROX_PREFIX_FIXED_SCALES == [01] ]] || exit 2
export QROX_PREFIX_SCALES=${QROX_PREFIX_SCALES:-$QROX_PREFIX_FIXED_SCALES}
[[ $QROX_PREFIX_UNROLL == [01] ]] || exit 2
[[ $QROX_PREFIX_SCALES == [01] ]] || exit 2
export QROX_PACK_PREFIX=0,0,1,1,0,1,0,0,1
if [[ ${QROX_REVERSE:-0} == 1 ]]; then export QROX_PACK_PREFIX=0,1,0,0,1,0,1,1,0; fi
if [[ ${QROX_COMPARE_BUSY_SPLIT:-0} == 1 ]]; then
  export QROX_MTP_BUSY_SPLIT=$QROX_PACK_PREFIX QROX_PACK_PREFIX=0,0,0,0,0,0,0,0,0
elif [[ ${QROX_COMPARE_SINGLE45:-0} == 1 ]]; then
  export QROX_SINGLE45=$QROX_PACK_PREFIX QROX_PACK_PREFIX=0,0,0,0,0,0,0,0,0
elif [[ ${QROX_COMPARE_TRIPLE:-0} == 1 ]]; then
  export QROX_MTP_PREFIX_PCT=0 QROX_MTP_KEEP_PCT=0 QROX_MTP_FIRST_PCT=0
  export QROX_PROFILE_Q6_DECODE=1
  export QROX_Q6_TRIPLE=$QROX_PACK_PREFIX QROX_PACK_PREFIX=0,0,0,0,0,0,0,0,0
elif [[ ${QROX_COMPARE_EARLY_PAIR:-0} == 1 ]]; then
  export QROX_MTP_STACK_PAIR=1 QROX_MTP_Q6_TWO=both QROX_MTP_TUNED_PAIR=1
  export QROX_MTP_EARLY_PAIR=$QROX_PACK_PREFIX QROX_PACK_PREFIX=0,0,0,0,0,0,0,0,0
elif [[ ${QROX_COMPARE_ALIGN_PAIR:-0} == 1 ]]; then
  export QROX_MTP_STACK_PAIR=1 QROX_MTP_Q6_TWO=both QROX_MTP_TUNED_PAIR=1
  export QROX_MTP_ALIGN_PAIR=$QROX_PACK_PREFIX QROX_PACK_PREFIX=0,0,0,0,0,0,0,0,0
elif [[ ${QROX_COMPARE_PF16_PAIR:-0} == 1 ]]; then
  export QROX_MTP_STACK_PAIR=1 QROX_MTP_Q6_TWO=both QROX_MTP_TUNED_PAIR=1
  export QROX_MTP_PF16_PAIR=$QROX_PACK_PREFIX QROX_PACK_PREFIX=0,0,0,0,0,0,0,0,0
elif [[ ${QROX_COMPARE_AHEAD_PAIR:-0} == 1 ]]; then
  export QROX_MTP_STACK_PAIR=1 QROX_MTP_Q6_TWO=both QROX_MTP_TUNED_PAIR=1
  export QROX_MTP_AHEAD_PAIR=$QROX_PACK_PREFIX QROX_PACK_PREFIX=0,0,0,0,0,0,0,0,0
elif [[ ${QROX_COMPARE_SCALE_PAIR:-0} == 1 ]]; then
  export QROX_MTP_STACK_PAIR=1 QROX_MTP_Q6_TWO=both QROX_MTP_TUNED_PAIR=1
  export QROX_MTP_SCALE_PAIR=$QROX_PACK_PREFIX QROX_PACK_PREFIX=0,0,0,0,0,0,0,0,0
elif [[ ${QROX_COMPARE_TUNED_PAIR:-0} == 1 ]]; then
  export QROX_MTP_STACK_PAIR=1 QROX_MTP_Q6_TWO=both QROX_MTP_TUNED_PAIR=$QROX_PACK_PREFIX
  export QROX_PACK_PREFIX=0,0,0,0,0,0,0,0,0
elif [[ ${QROX_COMPARE_GFNI_GROUP:-0} == 1 ]]; then
  export QROX_PROFILE_Q6_DECODE=1 QROX_Q6_GFNI_PACKED=1 QROX_Q6_GFNI_PF4=0
  export QROX_Q6_BLOCKS4=1 QROX_Q6_GFNI_GROUP=$QROX_PACK_PREFIX
  export QROX_PACK_PREFIX=0,0,0,0,0,0,0,0,0
elif [[ ${QROX_COMPARE_GFNI_PF4:-0} == 1 ]]; then
  export QROX_PROFILE_Q6_DECODE=1 QROX_Q6_GFNI_PACKED=0
  export QROX_Q6_BLOCKS4=1 QROX_Q6_GFNI_GATE=1 QROX_Q6_GFNI_PF4=$QROX_PACK_PREFIX
  export QROX_PACK_PREFIX=0,0,0,0,0,0,0,0,0
elif [[ ${QROX_COMPARE_GFNI_GATE:-0} == 1 ]]; then
  export QROX_PROFILE_Q6_DECODE=1 QROX_Q6_GFNI_PACKED=0
  export QROX_Q6_BLOCKS4=1 QROX_Q6_GFNI_GATE=$QROX_PACK_PREFIX
  if [[ ${QROX_COMPARE_GFNI_DOWN:-0} == 1 ]]; then
    export QROX_Q6_GFNI_DOWN=$QROX_PACK_PREFIX
  fi
  export QROX_PACK_PREFIX=0,0,0,0,0,0,0,0,0
elif [[ ${QROX_COMPARE_GFNI_PACKED:-0} == 1 ]]; then
  export QROX_PROFILE_Q6_DECODE=1
  export QROX_Q6_BLOCKS4=1 QROX_Q6_GFNI_PACKED=$QROX_PACK_PREFIX
  export QROX_PACK_PREFIX=0,0,0,0,0,0,0,0,0
elif [[ ${QROX_COMPARE_GFNI_DOWN:-0} == 1 ]]; then
  export QROX_Q6_BLOCKS4=1 QROX_Q6_GFNI_DOWN=$QROX_PACK_PREFIX
  export QROX_PACK_PREFIX=0,0,0,0,0,0,0,0,0
elif [[ ${QROX_COMPARE_BORROW_Z:-0} == 1 ]]; then
  export QROX_GDN_INPUT_PAIR=1 QROX_GDN_BORROW_Z=$QROX_PACK_PREFIX
  export QROX_PACK_PREFIX=0,0,0,0,0,0,0,0,0
elif [[ ${QROX_COMPARE_Q6_ROWS:-0} == 1 ]]; then
  export QROX_Q6_ROW_GATE=$QROX_PACK_PREFIX QROX_Q6_SHUFFLE_DOWN=$QROX_PACK_PREFIX
  export QROX_PACK_PREFIX=0,0,0,0,0,0,0,0,0
elif [[ ${QROX_COMPARE_COMPACT_REJECT:-0} == 1 ]]; then
  export QROX_MTP_REJECT_HEAD=1 QROX_MTP_COMPACT_REJECT=$QROX_PACK_PREFIX QROX_PACK_PREFIX=0,0,0,0,0,0,0,0,0
elif [[ ${QROX_COMPARE_Q8_BIAS:-0} == 1 ]]; then
  export QROX_Q8_BIAS=$QROX_PACK_PREFIX QROX_PACK_PREFIX=0,0,0,0,0,0,0,0,0
elif [[ ${QROX_COMPARE_SIGN_ROWS:-0} == 1 ]]; then
  sign_mode=${QROX_SIGN_MODE:-12}
  [[ $sign_mode == 11 || $sign_mode == 12 || $sign_mode == 14 || $sign_mode == 32 || $sign_mode == 52 || $sign_mode == 64 || $sign_mode == 65 || $sign_mode == 66 || $sign_mode == 524 || $sign_mode == 534 || $sign_mode == 544 || $sign_mode == 564 ]] || exit 2
  export QROX_GDN_PAIR_ROWS=${QROX_PACK_PREFIX//1/$sign_mode} QROX_PACK_PREFIX=0,0,0,0,0,0,0,0,0
elif [[ ${QROX_COMPARE_JOIN_BA:-0} == 1 ]]; then
  export QROX_GDN_JOIN_BA=$QROX_PACK_PREFIX QROX_PACK_PREFIX=0,0,0,0,0,0,0,0,0
elif [[ ${QROX_COMPARE_UNROLL_HEAD:-0} == 1 ]]; then
  export QROX_MTP_UNROLL_HEAD=$QROX_PACK_PREFIX QROX_PACK_PREFIX=0,0,0,0,0,0,0,0,0
elif [[ ${QROX_COMPARE_LOW_WINDOW:-0} == 1 ]]; then
  export QROX_MTP_LOW_WINDOW=$QROX_PACK_PREFIX QROX_PACK_PREFIX=0,0,0,0,0,0,0,0,0
elif [[ ${QROX_COMPARE_SINGLE_WINDOW:-0} == 1 ]]; then
  export QROX_MTP_SINGLE_WINDOW=$QROX_PACK_PREFIX QROX_PACK_PREFIX=0,0,0,0,0,0,0,0,0
elif [[ ${QROX_COMPARE_WEAK_WINDOW:-0} == 1 ]]; then
  export QROX_MTP_WEAK_WINDOW=$QROX_PACK_PREFIX QROX_PACK_PREFIX=0,0,0,0,0,0,0,0,0
elif [[ ${QROX_COMPARE_FIRST_WINDOW:-0} == 1 ]]; then
  export QROX_MTP_FIRST_WINDOW=$QROX_PACK_PREFIX QROX_PACK_PREFIX=0,0,0,0,0,0,0,0,0
elif [[ ${QROX_COMPARE_SHARE_TOKEN:-0} == 1 ]]; then
  export QROX_MTP_SHARE_TOKEN=$QROX_PACK_PREFIX QROX_PACK_PREFIX=0,0,0,0,0,0,0,0,0
elif [[ ${QROX_COMPARE_DIRECT_GATE2:-0} == 1 ]]; then
  export QROX_DIRECT_GATE2=$QROX_PACK_PREFIX QROX_PACK_PREFIX=0,0,0,0,0,0,0,0,0
  export QROX_DUAL_GATE=${QROX_DUAL_GATE:-0}
  [[ $QROX_DUAL_GATE == [01] ]] || exit 2
fi
"${QROX_BIN:-target/release/qrox}" "$model" --generate "$prompt" >"$log"
bash benches/check_greedy.sh "$log"
awk '
BEGIN {split(ENVIRON["QROX_MTP_COMPACT_REJECT"], compact, ","); split(ENVIRON["QROX_MTP_LOW_WINDOW"], low, ","); split(ENVIRON["QROX_GDN_PAIR_ROWS"], sign_rows, ","); split(ENVIRON["QROX_MTP_SINGLE_WINDOW"], single, ","); split(ENVIRON["QROX_GDN_JOIN_BA"], ba, ","); split(ENVIRON["QROX_MTP_WEAK_WINDOW"], weak, ","); split(ENVIRON["QROX_MTP_UNROLL_HEAD"], heads, ","); split(ENVIRON["QROX_MTP_FIRST_WINDOW"], windows, ","); split(ENVIRON["QROX_MTP_SHARE_TOKEN"], shares, ","); split(ENVIRON["QROX_PACK_PREFIX"], modes, ","); split(ENVIRON["QROX_DIRECT_GATE2"], gates, ",")}
/^single45=/ && ENVIRON["QROX_COMPARE_SINGLE45"]==1 {
    split(ENVIRON["QROX_SINGLE45"], single45_modes, ",")
    if ($1!="single45=" (single45_modes[++n45] ? "true":"false")) bad=1
    print
}
/^mtp_busy_split=/ && ENVIRON["QROX_COMPARE_BUSY_SPLIT"]==1 {
    split(ENVIRON["QROX_MTP_BUSY_SPLIT"], busy, ",")
    if ($1!="mtp_busy_split=" (busy[++nbusy]+0 ? "true":"false")) bad=1
}
/^mtp_expert_width=3 calls=[1-9]/ { nwide++ }
/^q6_gfni_group=/ && ENVIRON["QROX_COMPARE_GFNI_GROUP"]==1 {
    split(ENVIRON["QROX_Q6_GFNI_GROUP"], group_modes, ",")
    if ($1!="q6_gfni_group=" (group_modes[++group_round]+0 ? "true":"false")) bad=1
}
/^q6_gfni_packed=/ && ENVIRON["QROX_COMPARE_GFNI_GROUP"]==1 {
    if (++group_counts!=group_round || $1!="q6_gfni_packed=true" || $3!~/^down=[1-9][0-9]*$/ || $2!~/^gate_up=[1-9][0-9]*$/) bad=1
}
/^q6_gfni_pf4=/ && ENVIRON["QROX_COMPARE_GFNI_PF4"]==1 {
    split(ENVIRON["QROX_Q6_GFNI_PF4"], pf4_modes, ",")
    if ($1!="q6_gfni_pf4=" (pf4_modes[++pf4_round]+0 ? "true":"false")) bad=1
}
/^q6_gfni_packed=/ && ENVIRON["QROX_COMPARE_GFNI_PF4"]==1 {
    if (++pf4_counts!=pf4_round || $1!="q6_gfni_packed=false" || $3!="down=0" || $2!~/^gate_up=[1-9][0-9]*$/) bad=1
}
/^q6_gfni_gate=/ && ENVIRON["QROX_COMPARE_GFNI_GATE"]==1 {
    split(ENVIRON["QROX_Q6_GFNI_GATE"], gate_modes, ",")
    gate_enabled=gate_modes[++gate_round]+0
    if ($1!="q6_gfni_gate=" (gate_enabled ? "true":"false")) bad=1
}
/^q6_gfni_seed=/ && ENVIRON["QROX_COMPARE_GFNI_GATE"]==1 {
    if (++seed_counts!=gate_round || $1!="q6_gfni_seed=" (gate_enabled && ENVIRON["QROX_Q6_GFNI_SEED"]==1 ? "true":"false")) bad=1
}
/^q6_gfni_packed=/ && ENVIRON["QROX_COMPARE_GFNI_GATE"]==1 {
    if (++gate_counts!=gate_round || $1!="q6_gfni_packed=false" || $3!="down=0") bad=1
    split($2, gate_calls, "=")
    if ((gate_calls[2]+0>0)!=gate_enabled) bad=1
}
/^q6_gfni_packed=/ && ENVIRON["QROX_COMPARE_GFNI_PACKED"]==1 {
    split(ENVIRON["QROX_Q6_GFNI_PACKED"], modes_p, ",")
    split($2, gate_p, "=")
    split($3, down_p, "=")
    enabled_p=modes_p[++npk]+0
    if ($1!="q6_gfni_packed=" (enabled_p ? "true":"false") || (gate_p[2]+0>0)!=enabled_p || (down_p[2]+0>0)!=enabled_p) bad=1
}
/^q8_bias=/ && ENVIRON["QROX_COMPARE_Q8_BIAS"]==1 {
    split(ENVIRON["QROX_Q8_BIAS"], bias_modes, ",")
    if ($1!="q8_bias=" (bias_modes[++nbias]+0 ? "true":"false")) bad=1
}
/^q6_tuned_triple=/ && ENVIRON["QROX_COMPARE_TRIPLE"]==1 {
    split(ENVIRON["QROX_Q6_TRIPLE"], triple_modes, ",")
    split($2, hits, "=")
    if ($1!="q6_tuned_triple=" (triple_modes[++ntriple] ? "true":"false") || (hits[2]+0>0)!=triple_modes[ntriple]) bad=1
}
/^q6_early_pair=/ && ENVIRON["QROX_COMPARE_EARLY_PAIR"]==1 {
    split(ENVIRON["QROX_MTP_EARLY_PAIR"], early_modes, ",")
    split($2, hits, "=")
    if ($1!="q6_early_pair=" (early_modes[++nearly] ? "true":"false") || (hits[2]+0>0)!=early_modes[nearly]) bad=1
}
/^q6_align_pair=/ && ENVIRON["QROX_COMPARE_ALIGN_PAIR"]==1 {
    split(ENVIRON["QROX_MTP_ALIGN_PAIR"], align_modes, ",")
    split($2, hits, "=")
    if ($1!="q6_align_pair=" (align_modes[++nalign] ? "true":"false") || (hits[2]+0>0)!=align_modes[nalign]) bad=1
}
/^q6_pf16_pair=/ && ENVIRON["QROX_COMPARE_PF16_PAIR"]==1 {
    split(ENVIRON["QROX_MTP_PF16_PAIR"], pf16_modes, ",")
    split($2, hits, "=")
    if ($1!="q6_pf16_pair=" (pf16_modes[++npf16] ? "true":"false") || (hits[2]+0>0)!=pf16_modes[npf16]) bad=1
}
/^q6_ahead_pair=/ && ENVIRON["QROX_COMPARE_AHEAD_PAIR"]==1 {
    split(ENVIRON["QROX_MTP_AHEAD_PAIR"], ahead_modes, ",")
    split($2, hits, "=")
    if ($1!="q6_ahead_pair=" (ahead_modes[++nahead] ? "true":"false") || (hits[2]+0>0)!=ahead_modes[nahead]) bad=1
}
/^q6_scale_pair=/ && ENVIRON["QROX_COMPARE_SCALE_PAIR"]==1 {
    split(ENVIRON["QROX_MTP_SCALE_PAIR"], scale_modes, ",")
    if ($1!="q6_scale_pair=" (scale_modes[++nscale] ? "true":"false")) bad=1
}
/^q6_tuned_pair=/ && ENVIRON["QROX_COMPARE_SCALE_PAIR"]==1 {
    split($2, hits, "=")
    if ($1!="q6_tuned_pair=true" || hits[2]+0<=0) bad=1
    ntuned++
}
/^q6_tuned_pair=/ && ENVIRON["QROX_COMPARE_TUNED_PAIR"]==1 {
    split(ENVIRON["QROX_MTP_TUNED_PAIR"], tuned_modes, ",")
    split($2, hits, "=")
    if ($1!="q6_tuned_pair=" (tuned_modes[++ntuned] ? "true":"false") || (hits[2]+0>0)!=tuned_modes[ntuned]) bad=1
    print $0
}
/^q6_gfni_down=/ && ENVIRON["QROX_COMPARE_GFNI_DOWN"]==1 {
    split(ENVIRON["QROX_Q6_GFNI_DOWN"], gfni_modes, ",")
    split($2, hits, "=")
    if ($1!="q6_gfni_down=" (gfni_modes[++ng] ? "true":"false") || (hits[2]+0>0)!=gfni_modes[ng]) bad=1
    print $0
}
/^gdn_borrow_z=/ && ENVIRON["QROX_COMPARE_BORROW_Z"]==1 {
    split(ENVIRON["QROX_GDN_BORROW_Z"], borrow_modes, ",")
    split($2, hits, "=")
    if ($1!="gdn_borrow_z=" (borrow_modes[++nz] ? "true":"false") || (hits[2]+0>0)!=borrow_modes[nz]) bad=1
}
/^q6_centered_max=/ && ENVIRON["QROX_COMPARE_Q6_ROWS"]==1 {
    split(ENVIRON["QROX_Q6_ROW_GATE"], rows, ",")
    enabled=rows[++qr] ? "true" : "false"
    if (!index($0, " q6_blocks4=true ") || !index($0, " q6_shuffle_down=" enabled " q6_row_gate=" enabled " ")) bad=1
    print $0
}
/^mtp_compact_reject=/ && ENVIRON["QROX_COMPARE_COMPACT_REJECT"]==1 {
    if ($0!="mtp_compact_reject=" (compact[++cr] ? "true":"false")) bad=1
}
/^reject_head_calls=/ && ENVIRON["QROX_COMPARE_COMPACT_REJECT"]==1 {
    split($1,rc,"="); split($2,rs,"=")
    if (rc[2]+0<=0 || rs[2]+0<=0) bad=1
    rejects++
}
/^mtp_unroll_head=/ && ENVIRON["QROX_COMPARE_UNROLL_HEAD"]==1 {
    if ($0!="mtp_unroll_head=" (heads[++head] ? "true":"false")) bad=1
}
/^mtp_low_window=/ && ENVIRON["QROX_COMPARE_LOW_WINDOW"]==1 {
    if ($0!="mtp_low_window=" (low[++lw] ? "true":"false")) bad=1
}
/^mtp_first_bypassed=/ && ENVIRON["QROX_COMPARE_LOW_WINDOW"]==1 {
    split($1,bypass,"=")
    if (++reports!=lw || (!low[lw] && bypass[2]!=0)) bad=1
    if (ENVIRON["QROX_SYNTHETIC_SHIFT_DRAFT"]==1 && low[lw] && !bypass[2]) bad=1
    skipped+=bypass[2]
}
/^mtp_single_window=/ && ENVIRON["QROX_COMPARE_SINGLE_WINDOW"]==1 {
    if ($0!="mtp_single_window=" (single[++sw] ? "true":"false")) bad=1
}
/^mtp_first_bypassed=/ && ENVIRON["QROX_COMPARE_SINGLE_WINDOW"]==1 {
    split($1,bypass,"=")
    if (++reports!=sw || (!single[sw] && bypass[2]!=0)) bad=1
    skipped+=bypass[2]
}
/^mtp_weak_window=/ && ENVIRON["QROX_COMPARE_WEAK_WINDOW"]==1 {
    if ($0!="mtp_weak_window=" (weak[++w] ? "true":"false")) bad=1
}
/^mtp_first_window=/ && ENVIRON["QROX_COMPARE_FIRST_WINDOW"]==1 {
    if ($0!="mtp_first_window=" (windows[++window] ? "true":"false")) bad=1
}
/^mtp_share_token=/ && ENVIRON["QROX_COMPARE_SHARE_TOKEN"]==1 {
    if ($0!="mtp_share_token=" (shares[++share] ? "true":"false")) bad=1
}
/^fuse_gate2_calls=/ && ENVIRON["QROX_COMPARE_DIRECT_GATE2"]==1 {
    pair_gate_count=substr($1,index($1,"=")+1)
    if ($1 !~ /^fuse_gate2_calls=[1-9]/ || $2!="direct=" (gates[++gate] ? "true":"false")) bad=1
}
/^dual_gate_calls=/ && ENVIRON["QROX_COMPARE_DIRECT_GATE2"]==1 {
    if (++dual!=gate || $1!="dual_gate_calls=" pair_gate_count) bad=1
}
/^pack_prefix=/ {if ($0!="pack_prefix=" (modes[++round] ? "true":"false")) bad=1}
/^prefix_unroll=/ {if ($0!="prefix_unroll=" (modes[++ur] && ENVIRON["QROX_PREFIX_UNROLL"]+0 ? "true":"false")) bad=1}
/^prefix_scales=/ {if ($0!="prefix_scales=" (modes[++sc] && ENVIRON["QROX_PREFIX_SCALES"]+0 ? "true":"false")) bad=1}
/^prefix_fixed_scales=true$/ {if (!modes[sc] || seen_fixed[sc]++) bad=1; fixed++}
/^seq=0 ids=/ {if (++n==1) ref=$0; if ($0!=ref) bad=1}
/^gdn_join_ba=/ && ENVIRON["QROX_COMPARE_JOIN_BA"]==1 {
    if ($1!="gdn_join_ba=" (ba[++bj] ? "true":"false")) bad=1
    split($2,joins,"=")
}
/^mtp_expert_traffic_calls=/ {
    split($1,tc,"="); split($2,tu,"="); split($3,ts,"="); split($4,td,"=")
    if (tc[2]+0<=0 || tu[2]+0<=0 || td[2]+0>ts[2]+0 || ts[2]+0>tu[2]+0) bad=1
}
/^gdn_shift_calls=/ { split($1,shift_count,"="); shifted=shift_count[2] }
/^gdn_pair_rows=/ {
    split($2,i,"="); split($3,o,"="); split($4,d,"=")
    # Forced width three can leave no two-position GDN work.
    if (ENVIRON["QROX_COMPARE_TRIPLE"]==1 && $2=="input_calls=0" && $3=="output_calls=0" && $4=="direct_calls=0") {
        pairs++
        next
    }
    if (!i[2] || !o[2] || d[2]!=i[2]+o[2]) bad=1
    if ($1=="gdn_pair_rows=564" && shifted!=d[2]) bad=1
    shifted=0
    if (ENVIRON["QROX_COMPARE_JOIN_BA"]==1 && (bj!=pairs+1 || joins[2]+0!=ba[bj]*i[2])) bad=1
    if (ENVIRON["QROX_COMPARE_SIGN_ROWS"]==1 && $1!=("gdn_pair_rows=" sign_rows[pairs+1])) bad=1
    pairs++
}
END {
    if (fixed+0!=4*ENVIRON["QROX_PREFIX_FIXED_SCALES"]) bad=1
    if (ENVIRON["QROX_COMPARE_Q8_BIAS"]==1 && nbias!=9) bad=1
    if (ENVIRON["QROX_COMPARE_BUSY_SPLIT"]==1 && nbusy!=9) bad=1
    if (ENVIRON["QROX_COMPARE_SINGLE45"]==1 && n45!=9) bad=1
    if (ENVIRON["QROX_COMPARE_TRIPLE"]==1 && (ntriple!=9 || nwide!=9)) bad=1
    if (ENVIRON["QROX_COMPARE_GFNI_GROUP"]==1 && (group_counts!=9 || group_round!=9)) bad=1
    if (ENVIRON["QROX_COMPARE_GFNI_PF4"]==1 && (pf4_counts!=9 || pf4_round!=9)) bad=1
    if (ENVIRON["QROX_COMPARE_GFNI_GATE"]==1 && (gate_counts!=9 || gate_round!=9 || seed_counts!=9)) bad=1
    if (ENVIRON["QROX_COMPARE_GFNI_PACKED"]==1 && npk!=9) bad=1
    if (ENVIRON["QROX_COMPARE_EARLY_PAIR"]==1 && nearly!=9) bad=1
    if (ENVIRON["QROX_COMPARE_ALIGN_PAIR"]==1 && nalign!=9) bad=1
    if (ENVIRON["QROX_COMPARE_PF16_PAIR"]==1 && npf16!=9) bad=1
    if (ENVIRON["QROX_COMPARE_AHEAD_PAIR"]==1 && nahead!=9) bad=1
    if (ENVIRON["QROX_COMPARE_SCALE_PAIR"]==1 && (ntuned!=9 || nscale!=9)) bad=1
    if (ENVIRON["QROX_COMPARE_TUNED_PAIR"]==1 && ntuned!=9) bad=1
    if (ENVIRON["QROX_COMPARE_GFNI_DOWN"]==1 && ng!=9) bad=1
    if (ENVIRON["QROX_COMPARE_BORROW_Z"]==1 && nz!=9) bad=1
    if (ENVIRON["QROX_COMPARE_Q6_ROWS"]==1 && qr!=9) bad=1
    if (ENVIRON["QROX_COMPARE_COMPACT_REJECT"]==1 && (cr!=9 || rejects!=9)) bad=1
    if (ENVIRON["QROX_COMPARE_LOW_WINDOW"]==1) {
        if (lw!=9 || reports!=9) bad=1
        if (!skipped) print "No low-window bypasses, timing measures control overhead only"
    }
    if (ENVIRON["QROX_COMPARE_SINGLE_WINDOW"]==1) {
        if (sw!=9 || reports!=9) bad=1
        if (!skipped) print "No single-window bypasses, timing measures control overhead only"
    }
    exit (ENVIRON["QROX_COMPARE_WEAK_WINDOW"]==1 && w!=9) || (ENVIRON["QROX_COMPARE_UNROLL_HEAD"]==1 && head!=9) || (ENVIRON["QROX_COMPARE_FIRST_WINDOW"]==1 && window!=9) || (ENVIRON["QROX_COMPARE_SHARE_TOKEN"]==1 && share!=9) || (ENVIRON["QROX_COMPARE_DIRECT_GATE2"]==1 && (gate!=9 || dual!=9*ENVIRON["QROX_DUAL_GATE"])) || bad || n!=9 || ur!=9 || sc!=9 || round!=9 || pairs!=9}' "$log" || {
    echo "profile counters or run order differ" >&2
    grep -E '^(q6_gfni_group=|q6_gfni_pf4=|q6_gfni_packed=|q6_align_pair=|q6_early_pair=|q6_tuned_pair=|q6_tuned_triple=|mtp_expert_width=|gdn_pair_rows=|mtp_outcome=)' "$log" >&2
    exit 1
}
if [[ ${QROX_COMPARE_LOW_WINDOW:-0} == 1 ]]; then
    awk -f benches/mtp_first_stats.awk "$log"
fi
grep -E '^(mtp_busy_split=|mtp_expert_phases=|q8_bias=|q6_align_pair=|q6_early_pair=|q6_pf16_pair=|q6_ahead_pair=|q6_scale_pair=|q6_tuned_pair=|q6_gfni_gate=|q6_gfni_group=|q6_gfni_pf4=|q6_gfni_packed=|mtp_pair_projection=|mtp_expert_width=|q6_tuned_triple=|gdn_borrow_z=|gdn_conv3_calls=|mtp_compact_reject=|reject_head_calls=|mtp_low_window=|mtp_depth=|mtp_expert_traffic_calls=|mtp_outcome=|gdn_join_ba=|mtp_single_window=|mtp_single_pairs=|mtp_weak_window=|mtp_unroll_head=|mtp_first_window=|mtp_first_bypassed=|mtp_bypass_proposal_ms=|mtp_share_token=|blocks=|fuse_gate2_calls=|dual_gate_calls=|prefix_unroll=|prefix_scales=|prefix_fixed_scales=|gdn_fixed_two=|gdn_conv_calls=|pack_prefix=|threads=|usage=decode |mtp_calls=|mtp_committed=|gdn_shift_bytes=|gdn_shift_calls=|gdn_pair_rows=)' "$log"
