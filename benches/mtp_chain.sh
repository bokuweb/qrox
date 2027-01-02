#!/usr/bin/env bash
# Compare draft lengths and gating, or isolate one gated setting with
# QROX_COMPARE_CHAIN_PROBE=1, QROX_COMPARE_CHAIN_FAST=1, QROX_COMPARE_CHAIN_FLOOR=1, or
# QROX_COMPARE_CHAIN_Q5=1 (ABBA) / 2 (BAAB) for mixed Q5_K/Q6_K.
# QROX_COMPARE_CHAIN_THREADS=N compares QROX_THREADS against N after warming both.
set -euo pipefail
model=${1:?first GGUF shard}
prompt=${2:?prompt ID file}
export QROX_EXPECT_IDS=${3:?standard greedy ID file}
export QROX_PREDICT=$(awk '{ n+=NF } END {print n+0}' "$QROX_EXPECT_IDS")
threads=${QROX_THREADS:-4}
[[ $threads =~ ^[1-9][0-9]*$ ]]
export QROX_THREADS=$threads,$threads,$threads,$threads,$threads
export QROX_QSA_FLASH_INPUTS=1 QROX_Q8_EVEN=1 QROX_Q8_TASKS=${QROX_Q8_TASKS:-8}
export QROX_DRAFT_HEAD_COLUMNS=1 QROX_MMAP_Q8=1 QROX_MTP="$model" QROX_MTP_COARSE=2
export QROX_MTP_DRAFT=2,2,5,5,5 QROX_MTP_PREFIX_PCT=95,95,95,75,75
export QROX_MTP_KEEP_PCT=80,80,80,55,55 QROX_MTP_DEEP_KEEP_PCT=0,0,0,75,75
export QROX_MTP_CHAIN_GATE=0,0,0,0,1 QROX_MTP_SPLIT=1 QROX_MTP_GROUP_SPLIT=4
probe=${QROX_COMPARE_CHAIN_PROBE:-0}
export QROX_MTP_CHAIN_PROBE=0
probe_pct=${QROX_COMPARE_PROBE_PCT:-0}
[[ $probe_pct =~ ^([0-9]|[1-9][0-9]|100)$ ]] || exit 2
[[ $probe == 1 || $probe_pct == 0 ]] || exit 2
export QROX_MTP_PROBE_PCT=0
keep=${QROX_COMPARE_PROBE_KEEP_PCT:-0}
[[ $keep =~ ^([0-9]|[1-9][0-9]|100)$ && ($probe == 1 || $keep == 0) ]] || exit 2
export QROX_MTP_PROBE_KEEP_PCT=0
guard=${QROX_COMPARE_PROBE_GUARD:-0}
[[ $guard == 0 || ( $guard == 1 && $probe == 1 ) ]] || exit 2
export QROX_MTP_PROBE_GUARD=0
fast=${QROX_COMPARE_CHAIN_FAST:-0}
floor=${QROX_COMPARE_CHAIN_FLOOR:-0}
q5=${QROX_COMPARE_CHAIN_Q5:-0}
[[ $probe =~ ^[01]$ && $fast =~ ^[01]$ && $floor =~ ^[01]$ && $q5 =~ ^[012]$ ]] || exit 2
other=${QROX_COMPARE_CHAIN_THREADS:-0}
[[ $other =~ ^(0|[1-9][0-9]*)$ && $other != "$threads" ]] || exit 2
(( probe + fast + floor + (q5 != 0) + (other != 0) <= 1 )) || exit 2
if [[ $other != 0 ]]; then
    export QROX_THREADS=$threads,$other,$threads,$other,$other,$threads
    export QROX_MTP_DRAFT=5 QROX_MTP_PREFIX_PCT=75 QROX_MTP_KEEP_PCT=55
    export QROX_MTP_DEEP_KEEP_PCT=75 QROX_MTP_CHAIN_GATE=1 QROX_MTP_CHAIN_FAST=0
    export QROX_MTP_FIRST_PCT=40 QROX_GDN_INPUT_PAIR=1 QROX_GDN_REUSE_PAIR=1 QROX_GDN_BORROW_Z=1
elif [[ $q5 != 0 ]]; then
    export QROX_THREADS=$threads,$threads,$threads,$threads,$threads,$threads
    export QROX_MTP_DRAFT=5 QROX_MTP_PREFIX_PCT=75 QROX_MTP_KEEP_PCT=55
    export QROX_MTP_DEEP_KEEP_PCT=75 QROX_MTP_CHAIN_GATE=1 QROX_MTP_CHAIN_FAST=0
    export QROX_MTP_FIRST_PCT=40 QROX_WIDE_Q45=0 QROX_SHARE_Q45=0,1,0,1,1,0
    if [[ $q5 == 2 ]]; then export QROX_SHARE_Q45=1,0,1,0,0,1; fi
elif [[ $floor == 1 ]]; then
    # Warm up once, then reverse the order to balance thermal drift.
    export QROX_THREADS=$threads,$threads,$threads,$threads,$threads,$threads,$threads
    export QROX_MTP_DRAFT=5 QROX_MTP_PREFIX_PCT=75 QROX_MTP_KEEP_PCT=55
    export QROX_MTP_DEEP_KEEP_PCT=75 QROX_MTP_CHAIN_GATE=1 QROX_MTP_CHAIN_FAST=0
    export QROX_MTP_FIRST_PCT=0,0,40,60,60,40,0
elif [[ $probe == 1 ]]; then
    # Warm up both policies, then ABBA. Zero preserves the 99.99% probe.
    export QROX_MTP_PROBE_PCT=0,$probe_pct,0,$probe_pct,$probe_pct,0
    export QROX_THREADS=$threads,$threads,$threads,$threads,$threads,$threads
    export QROX_MTP_DRAFT=5 QROX_MTP_PREFIX_PCT=75 QROX_MTP_KEEP_PCT=55
    export QROX_MTP_DEEP_KEEP_PCT=75 QROX_MTP_CHAIN_GATE=1 QROX_MTP_CHAIN_FAST=0
    export QROX_MTP_FIRST_PCT=40 QROX_MTP_CHAIN_PROBE=0,1,0,1,1,0
    if [[ $guard == 1 ]]; then
        export QROX_MTP_CHAIN_PROBE=1,1,1,1,1,1 QROX_MTP_PROBE_PCT=$probe_pct
        export QROX_MTP_PROBE_KEEP_PCT=$keep QROX_MTP_PROBE_GUARD=0,1,0,1,1,0
    elif [[ $keep != 0 ]]; then
        # Hold the extension policy constant and vary only the extra token.
        export QROX_MTP_CHAIN_PROBE=1,1,1,1,1,1 QROX_MTP_PROBE_PCT=$probe_pct
        export QROX_MTP_PROBE_KEEP_PCT=0,$keep,0,$keep,$keep,0
    fi
elif [[ $fast == 1 ]]; then
    # Warm up both policies, then ABBA and BAAB at equal confidence.
    export QROX_THREADS=$threads,$threads,$threads,$threads,$threads,$threads,$threads,$threads,$threads,$threads,$threads
    export QROX_MTP_DRAFT=5 QROX_MTP_PREFIX_PCT=75 QROX_MTP_KEEP_PCT=55
    export QROX_MTP_DEEP_KEEP_PCT=75 QROX_MTP_CHAIN_GATE=1 QROX_MTP_CHAIN_FAST=0,1,0,0,1,1,0,1,0,0,1
else
    export QROX_MTP_CHAIN_FAST=0
fi
export QROX_MTP_END=1 QROX_PROFILE_GDN_PAIR=1 QROX_PROFILE_MTP_EXPERTS=1 QROX_MTP_REJECT_HEAD=0
export QROX_MTP_COARSE_ROWS=32768 QROX_MTP_LIVE_RUN=1
export QROX_DRAFT_TRACE=1
log=$(mktemp)
trap 'rm -f "$log"' EXIT
"${QROX_BIN:-target/release/qrox}" "$model" --generate "$prompt" >"$log"
if [[ $floor == 1 ]]; then
    awk -f benches/mtp_first_stats.awk "$log" >/dev/null
fi
if [[ $other != 0 ]]; then
    bash benches/check_greedy.sh "$log"
    awk -v by_width="${QROX_PROFILE_MTP_WIDTH:-0}" -f benches/mtp_outcomes.awk "$log"
    awk -f benches/mtp_threads.awk "$log"
    exit 0
fi
awk -v guard="$guard" -v keep="$keep" -v pct="$probe_pct" -v probe="$probe" -v fast="$fast" -v sweep="$floor" -v q5="$q5" '
BEGIN { split(ENVIRON[probe ? "QROX_MTP_CHAIN_PROBE" : "QROX_MTP_CHAIN_FAST"], modes, ","); split(ENVIRON["QROX_MTP_FIRST_PCT"], floors, ","); rounds=(probe || q5) ? 6 : sweep ? 7 : fast ? 11 : 5 }
/^mtp_probe_guard=true$/ {
    if (!guard || guarded[n+1]++ || (n!=1 && n!=3 && n!=4)) bad=1
    guard_checks++
}
/^mtp_probe_keep_pct=/ {
    if (!keep || $0!="mtp_probe_keep_pct=" keep || retained[n+1]++ || (!guard && n!=1 && n!=3 && n!=4)) bad=1
    checks++
}
/^mtp_probe_pct=/ {
    if (!probe || !pct || !modes[n+1] || $0!="mtp_probe_pct=" pct || seen_pct[n+1]++) bad=1
    probes++
}
/^mtp_chain_(fast|probe)=true$/ { quick++; if ($0 != (probe ? "mtp_chain_probe=true" : "mtp_chain_fast=true") || !modes[n+1] || active[n+1]++) bad=1 }
(probe || fast || sweep) && /^usage=decode / {
    for (i=1;i<=NF;i++) if ($i ~ /^major=/) faults[n+1]=substr($i,7)
}
(probe || fast || sweep) && /^threads=/ {
    for (i=1;i<=NF;i++) if ($i ~ /^per_seq_tps=/) rate[n+1]=substr($i,13)
}
sweep && /^mtp_first_pct=/ {
    if (++seen!=n+1 || $0!="mtp_first_pct=" floors[seen]) bad=1
}
sweep && /^mtp_first_score=/ && $2=="bypass=1" {
    skipped++
    correct+=($3=="hit=1")
}
sweep && /^mtp_first_bypassed=/ {
    if (++reports!=n+1 || $0!="mtp_first_bypassed=" (skipped+0)) bad=1
}
sweep && /^mtp_routes=/ {
    if ($3 !~ /^kept=[1-6]$/ || $4 !~ /^row_bytes=[1-9][0-9]*$/ ||
        $5 !~ /^unique_bytes=[1-9][0-9]*$/) bad=1
    if (row && row!=substr($4,11)+0) bad=1
    row=substr($4,11)+0
    kept+=substr($3,6)
    bytes+=substr($5,14)
    calls++
}
sweep && /^mtp_expert_traffic_calls=/ {
    if (++traffic!=n+1 || $1!="mtp_expert_traffic_calls=" (calls+0) ||
        $2!="unique_bytes=" sprintf("%.0f",bytes) ||
        $3!="suffix_bytes=" sprintf("%.0f",bytes-calls*row)) bad=1
}
sweep && /^mtp_committed=/ {
    if (++commits!=n+1 || $1!="mtp_committed=" (kept+0) || $2!="mtp_replayed=0") bad=1
}
sweep && /^seq=0 ids=/ {
    # Prefill emitted the first token. Include bypasses and any scalar tail.
    scalar=ENVIRON["QROX_PREDICT"]-1-kept
    if (!row || scalar<skipped || commits!=n+1 || traffic!=n+1 || reports!=n+1) bad=1
    printf "floor_work=%d target_calls=%d scalar=%d decode_expert_bytes=%.0f\n", n+1, calls+scalar, scalar, bytes+row*scalar
    calls=kept=bytes=row=0
    if (rate[n+1]+0<=0 || !(n+1 in faults)) bad=1
    printf "floor_round=%d pct=%d skipped=%d correct_skipped=%d tps=%s major=%s\n", n+1, floors[n+1], skipped, correct, rate[n+1], faults[n+1]
    skipped=correct=0
}
/^mtp_live_run=true$/ { live++ }
/^seq=0 ids=/ {
    if (++n == 1) ref=$0
    if ($0 != ref) bad=1
}
/^mtp_chain_gate=true$/ { enabled++; at=n+1 }
/^(gdn_conv_calls=|gdn_fixed_two=|gdn_pair_rows=|mtp_join=|threads=|decode_live=|mtp_skipped_inputs=|mtp_depth=|mtp_expert_traffic_calls=)/ { print }
END {
    expected=(guard || keep) ? 6 : 3
    if (guard_checks+0 != (guard ? 3 : 0) || checks+0 != (keep ? (guard ? 6 : 3) : 0) || probes+0 != (pct ? expected : 0) || live != 1 || n != rounds || enabled != ((probe || fast || sweep || q5) ? rounds : 1) || (sweep && (seen!=rounds || reports!=rounds)) || quick != (probe ? expected : fast ? 5 : 0) || at != rounds || bad) {
        print "inconsistent live rounds, profile counters, gate settings or token IDs" > "/dev/stderr"
        exit 1
    }
    if (probe || fast) for (i=(probe ? 3 : 4);i<=rounds;i+=2) {
        a=i+(guard ? guarded[i] : keep ? retained[i] : modes[i]); b=2*i+1-a
        if (rate[a]+0 <= 0 || rate[b]+0 <= 0) exit 1
        printf "pair=%d base_tps=%s fast_tps=%s ratio=%.4f base_major=%s fast_major=%s\n", int((i-1)/2), rate[a], rate[b], rate[b]/rate[a], (a in faults ? faults[a] : "unknown"), (b in faults ? faults[b] : "unknown")
    }
}' "$log"
if [[ $q5 != 0 ]]; then awk -f benches/mtp_q5.awk "$log"; fi
awk -v by_width="${QROX_PROFILE_MTP_WIDTH:-0}" -f benches/mtp_outcomes.awk "$log"
bash benches/check_greedy.sh "$log"
