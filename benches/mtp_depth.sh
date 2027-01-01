#!/usr/bin/env bash
# Warm up once, then compare greedy / one / two / confidence-limited five
# and reverse the order in one process. Keep token IDs out of stdout.
set -euo pipefail
model=${1:?first Qwen4 GGUF shard with MTP}
prompt=${2:?prompt token IDs}
threads=${QROX_THREADS:-32}
export QROX_PREDICT=${QROX_PREDICT:-112}
[[ $threads =~ ^[1-9][0-9]*$ && $QROX_PREDICT =~ ^[1-9][0-9]*$ ]] || exit 2
umask 077
log=$(mktemp)
trap 'rm -f "$log"' EXIT
export QROX_THREADS=$threads,$threads,$threads,$threads,$threads,$threads,$threads,$threads,$threads
export QROX_MMAP_Q8=1 QROX_MTP="$model" QROX_MTP_COARSE=2
export QROX_MTP_DRAFT=0,0,1,2,5,5,2,1,0 QROX_DRAFT_TRACE=1 QROX_MTP_END=1
export QROX_MTP_FIRST_PCT=0,0,0,0,40,40,0,0,0 QROX_MTP_PREFIX_PCT=0,0,0,0,80,80,0,0,0
expected=6
case ${QROX_COMPARE_TAIL_PAUSE:-0},${QROX_COMPARE_PREFIX_PCT:-0},${QROX_COMPARE_HEAD_COLUMNS:-0},${QROX_COMPARE_KEEP_PCT:-0} in
    0,0,0,0)
        case ${QROX_COMPARE_MTP_INPUTS:-0} in
            0) ;;
            1|2|3|4)
                expected=8
                export QROX_MTP_DRAFT=0,1,1,1,1,1,1,1,1
                export QROX_MTP_FIRST_PCT=0 QROX_MTP_PREFIX_PCT=0 QROX_MTP_KEEP_PCT=0
                export QROX_MTP_SPLIT=1 QROX_MTP_GROUP_SPLIT=4
                export QROX_TRIM_SUFFIX=0 QROX_MTP_TRIM_INPUTS=0,0,1,1,0,1,0,0,1
                if [[ $QROX_COMPARE_MTP_INPUTS == 4 ]]; then
                    export QROX_GDN_PAIR_ROWS=0,0,33,33,0,33,0,0,33 QROX_PROFILE_GDN_PAIR=1
                    export QROX_MTP_TRIM_INPUTS=1 QROX_MTP_TRIM_RESIDUAL=1
                elif [[ $QROX_COMPARE_MTP_INPUTS == 3 ]]; then
                    export QROX_MTP_COMPACT_PAIR=$QROX_MTP_TRIM_INPUTS QROX_MTP_TRIM_RESIDUAL=1 QROX_MTP_TRIM_INPUTS=1
                elif [[ $QROX_COMPARE_MTP_INPUTS == 2 ]]; then
                    export QROX_MTP_TRIM_RESIDUAL=$QROX_MTP_TRIM_INPUTS QROX_MTP_TRIM_INPUTS=1
                fi
                ;;
            *) exit 2 ;;
        esac
        ;;
    0,0,0,6)
        # Compare two draft policies with identical first-token handling.
        expected=8
        depth=${QROX_COMPARE_SECOND_DEPTH:-2}
        [[ $depth =~ ^[2-5]$ ]] || exit 2
        keep=${QROX_COMPARE_SECOND_KEEP:-60}
        extend=${QROX_COMPARE_SECOND_EXTEND:-80}
        [[ $keep =~ ^([1-9][0-9]?|100)$ && $extend =~ ^([1-9][0-9]?|100)$ ]] || exit 2
        deep=${QROX_COMPARE_SECOND_DEEP_KEEP:-0}
        [[ $deep =~ ^(0|[1-9][0-9]?|100)$ ]] || exit 2
        (( keep <= extend && (deep == 0 || (depth >= 3 && deep >= keep)) )) || exit 2
        # Reverse both four-run blocks together to balance cold-page costs.
        reverse=${QROX_COMPARE_SECOND_FIRST:-0}
        [[ $reverse == [01] ]] || exit 2
        schedule() {
            local a=$1 b=$2
            if [[ $reverse == 1 ]]; then a=$2 b=$1; fi
            echo "0,$a,$b,$b,$a,$b,$a,$a,$b"
        }
        export QROX_MTP_SPLIT=1 QROX_MTP_GROUP_SPLIT=4 QROX_MTP_FIRST_PCT=0
        export QROX_MTP_DRAFT="$(schedule 2 "$depth")"
        export QROX_MTP_PREFIX_PCT="$(schedule 95 "$extend")"
        export QROX_MTP_KEEP_PCT="$(schedule 80 "$keep")"
        export QROX_MTP_DEEP_KEEP_PCT="$(schedule 0 "$deep")"
        if [[ -n ${QROX_COMPARE_REJECT_PCT:-} ]]; then
            [[ $QROX_COMPARE_REJECT_PCT =~ ^([1-9][0-9]?|100)$ ]] || exit 2
            # Match both policies on every parameter except the one-shot floor.
            export QROX_MTP_DRAFT="$(schedule "$depth" "$depth")"
            export QROX_MTP_PREFIX_PCT="$(schedule "$extend" "$extend")"
            export QROX_MTP_KEEP_PCT="$(schedule "$keep" "$keep")"
            export QROX_MTP_DEEP_KEEP_PCT="$(schedule "$deep" "$deep")"
            export QROX_MTP_REJECT_PCT="$(schedule 0 "$QROX_COMPARE_REJECT_PCT")"
        fi
        ;;
    0,0,0,[1-5])
        expected=8
        export QROX_MTP_DRAFT=0,5,5,5,5,5,5,5,5
        export QROX_MTP_FIRST_PCT=0,40,40,40,40,40,40,40,40
        export QROX_MTP_PREFIX_PCT=0,80,80,80,80,80,80,80,80
        if [[ $QROX_COMPARE_KEEP_PCT == 1 ]]; then
            export QROX_MTP_KEEP_PCT=0,80,40,40,80,40,80,80,40
        elif [[ $QROX_COMPARE_KEEP_PCT == [345] ]]; then
            # Fixed one-token draft vs confidence-limited drafts, same expert layout.
            export QROX_MTP_SPLIT=1 QROX_MTP_GROUP_SPLIT=4
            if [[ $QROX_COMPARE_KEEP_PCT == 3 ]]; then
                export QROX_MTP_DRAFT=0,1,5,5,1,5,1,1,5
                export QROX_MTP_FIRST_PCT=0,0,40,40,0,40,0,0,40
            elif [[ $QROX_COMPARE_KEEP_PCT == 5 ]]; then
                # Hold depth and tail thresholds constant. Only gate the first guess.
                export QROX_MTP_DRAFT=0,2,2,2,2,2,2,2,2
                gate=${QROX_COMPARE_FIRST_PCT:-40}
                [[ $gate =~ ^([1-9][0-9]?|100)$ ]] || exit 2
                export QROX_MTP_FIRST_PCT=0,0,$gate,$gate,0,$gate,0,0,$gate
            else
                export QROX_MTP_DRAFT=0,1,2,2,1,2,1,1,2
                export QROX_MTP_FIRST_PCT=0
            fi
            export QROX_MTP_PREFIX_PCT=0,0,95,95,0,95,0,0,95
            export QROX_MTP_KEEP_PCT=0,0,80,80,0,80,0,0,80
            if [[ $QROX_COMPARE_KEEP_PCT == 5 ]]; then
                export QROX_MTP_PREFIX_PCT=0,95,95,95,95,95,95,95,95
                export QROX_MTP_KEEP_PCT=0,80,80,80,80,80,80,80,80
            fi
        else
            export QROX_MTP_PREFIX_PCT=0,80,95,95,80,95,80,80,95
            export QROX_MTP_KEEP_PCT=0,80,80,80,80,80,80,80,80
        fi
        ;;
    0,0,2,0)
        expected=8
        export QROX_MTP_DRAFT=0,1,1,1,1,1,1,1,1
        export QROX_MTP_FIRST_PCT=0 QROX_MTP_PREFIX_PCT=0 QROX_MTP_KEEP_PCT=0
        export QROX_MTP_SPLIT=1 QROX_MTP_GROUP_SPLIT=4
        export QROX_MTP_REJECT_HEAD=0 QROX_DRAFT_HEAD_COLUMNS=1
        export QROX_MTP_HEAD_MIX=0,0,1,1,0,1,0,0,1
        ;;
    0,0,1,0)
        expected=8
        export QROX_MTP_DRAFT=0,5,5,5,5,5,5,5,5
        export QROX_MTP_FIRST_PCT=0,40,40,40,40,40,40,40,40
        export QROX_MTP_PREFIX_PCT=0,80,80,80,80,80,80,80,80
        export QROX_MTP_REJECT_HEAD=0 QROX_DRAFT_HEAD_COLUMNS=0,0,1,1,0,1,0,0,1
        ;;
    0,1,0,0)
        expected=8
        export QROX_MTP_DRAFT=0,5,5,5,5,5,5,5,5
        export QROX_MTP_FIRST_PCT=0,40,40,40,40,40,40,40,40
        export QROX_MTP_PREFIX_PCT=0,80,60,70,90,90,70,60,80
        ;;
    1,0,0,0)
        expected=8
        export QROX_MTP_DRAFT=0,5,5,5,5,5,5,5,5
        export QROX_MTP_FIRST_PCT=0,40,40,40,40,40,40,40,40
        export QROX_MTP_PREFIX_PCT=0,80,80,80,80,80,80,80,80
        export QROX_MTP_TAIL_PAUSE=0,0,1,1,0,1,0,0,1
        ;;
    *) exit 2 ;;
esac
export QROX_LIVE_MIX=1 QROX_LIVE_COLUMNS=1 QROX_LIVE_GDN=1 QROX_LIVE_QSA=1
case ${QROX_COMPARE_MTP_ROUTER:-0} in
    0) export QROX_LIVE_ROUTER=1 ;;
    1)
        [[ $expected == 6 ]] || exit 2
        expected=8
        export QROX_MTP_DRAFT=0,1,1,1,1,1,1,1,1
        export QROX_MTP_FIRST_PCT=0 QROX_MTP_PREFIX_PCT=0 QROX_MTP_KEEP_PCT=0
        export QROX_MTP_SPLIT=1 QROX_MTP_GROUP_SPLIT=4 QROX_ROUTER_BF16=0
        export QROX_LIVE_ROUTER=1 QROX_LIVE_ROUTER_TILE=0,0,1,1,0,1,0,0,1
        ;;
    3|4)
        [[ $expected == 6 ]] || exit 2
        expected=8
        d=$QROX_COMPARE_MTP_ROUTER
        export QROX_MTP_DRAFT=0,$d,$d,$d,$d,$d,$d,$d,$d
        export QROX_MTP_FIRST_PCT=0 QROX_MTP_PREFIX_PCT=0 QROX_MTP_KEEP_PCT=0
        export QROX_MTP_SPLIT=1 QROX_MTP_GROUP_SPLIT=4
        export QROX_LIVE_ROUTER=0,0,1,1,0,1,0,0,1
        ;;
    *) exit 2 ;;
esac
if [[ ${QROX_COMPARE_MTP_COPY:-0} =~ ^[123]$ ]]; then
    [[ $expected == 6 ]] || exit 2
    expected=8
    export QROX_MTP_DRAFT=0,5,5,5,5,5,5,5,5
    export QROX_MTP_FIRST_PCT=0 QROX_MTP_PREFIX_PCT=0 QROX_MTP_KEEP_PCT=0
    export QROX_MTP_SPLIT=1 QROX_MTP_GROUP_SPLIT=4
    export QROX_MTP_COPY_MIN=0,0,1,1,0,1,0,0,1 QROX_MTP_COPY_WIDE=0
    export QROX_MTP_PLAN_FIRST=0
    if [[ $QROX_COMPARE_MTP_COPY != 1 ]]; then
        export QROX_MTP_DRAFT=0,2,2,2,2,2,2,2,2
        export QROX_MTP_PREFIX_PCT=0,95,95,95,95,95,95,95,95
        export QROX_MTP_KEEP_PCT=0,80,80,80,80,80,80,80,80
        export QROX_MTP_COPY_WIDE=0,0,1,1,0,1,0,0,1
        if [[ $QROX_COMPARE_MTP_COPY == 3 ]]; then
            export QROX_MTP_PLAN_FIRST=$QROX_MTP_COPY_WIDE
            export QROX_MTP_COPY_MIN=0,1,1,1,1,1,1,1,1 QROX_MTP_COPY_WIDE=0,1,1,1,1,1,1,1,1
        fi
    fi
fi
if [[ ${QROX_COMPARE_MTP_QUEUE:-0} != 0 || ${QROX_COMPARE_REUSE_MIX:-0} == 1 ]]; then
    q=${QROX_COMPARE_MTP_QUEUE:-1}
    [[ $expected == 6 && $q =~ ^[12]$ ]] || exit 2
    expected=8
    export QROX_MTP_DRAFT=0,1,1,1,1,1,1,1,1
    export QROX_MTP_FIRST_PCT=0 QROX_MTP_PREFIX_PCT=0 QROX_MTP_KEEP_PCT=0
    export QROX_MTP_SPLIT=1 QROX_MTP_GROUP_SPLIT=4 QROX_MTP_STACK_PAIR=1
    export QROX_PROFILE_MTP_EXPERTS=1 QROX_MTP_SPLIT_TAIL=0
    if [[ ${QROX_COMPARE_REUSE_MIX:-0} == 1 ]]; then
        [[ ${QROX_COMPARE_MTP_QUEUE:-0} == 0 ]] || exit 2
        export QROX_MTP_QUEUE_LOCAL=0 QROX_REUSE_MIX=0,0,1,1,0,1,0,0,1
    else
        export QROX_MTP_QUEUE_LOCAL=0,0,$q,$q,0,$q,0,0,$q
    fi
fi
if [[ ${QROX_COMPARE_MTP_ROWS:-0} != 0 ]]; then
    r=$QROX_COMPARE_MTP_ROWS
    [[ $expected == 6 && $r =~ ^[1-9][0-9]{2,5}$ ]] || exit 2
    (( r >= 128 && r < 248320 && r % 16 == 0 )) || exit 2
    expected=8
    export QROX_MTP_DRAFT=0,1,1,1,1,1,1,1,1
    export QROX_MTP_FIRST_PCT=0 QROX_MTP_PREFIX_PCT=0 QROX_MTP_KEEP_PCT=0
    export QROX_MTP_SPLIT=1 QROX_MTP_GROUP_SPLIT=4
    export QROX_MTP_COARSE_ROWS=248320,248320,$r,$r,248320,$r,248320,248320,$r
    case ${QROX_COMPARE_ADAPT_ROWS:-0} in
        0) export QROX_MTP_ADAPT_ROWS=0 ;;
        1|2) export QROX_MTP_ADAPT_ROWS=0,0,1,1,0,1,0,0,1 ;;
        *) exit 2 ;;
    esac
    depth=${QROX_COMPARE_ROWS_DEPTH:-1}
    if [[ ${QROX_COMPARE_ADAPT_ROWS:-0} == 2 ]]; then depth=2; fi
    [[ $depth == 1 || $depth == 2 ]] || exit 2
    if [[ $depth == 2 ]]; then
        export QROX_MTP_DRAFT=0,2,2,2,2,2,2,2,2
        export QROX_MTP_KEEP_PCT=0,80,80,80,80,80,80,80,80
        export QROX_MTP_PREFIX_PCT=0,95,95,95,95,95,95,95,95
    fi
fi
if [[ ${QROX_COMPARE_EXPERT_GUARD:-0} != 0 ]]; then
    d=$QROX_COMPARE_EXPERT_GUARD
    [[ $expected == 6 && $d =~ ^[2-5]$ && $threads -ge 2 ]] || exit 2
    # Greedy warmup, one draft, fixed depth, guarded depth, greedy, reverse.
    export QROX_MTP_DRAFT=0,1,$d,$d,0,0,$d,$d,1
    export QROX_MTP_EXPERT_GUARD=0,0,0,1,0,0,1,0,0
    export QROX_PROFILE_MTP_EXPERTS=1 QROX_MTP_END=0
    export QROX_MTP_FIRST_PCT=0 QROX_MTP_PREFIX_PCT=0 QROX_MTP_KEEP_PCT=0
fi
export QROX_LIVE_PLE=1 QROX_BORROW_PAIR=1 QROX_FUSE_GATE2=1 QROX_GDN_PREFIX=1
"${QROX_BIN:-target/release/qrox}" "$model" --generate "$prompt" >"$log"
bash "$(dirname "$0")/check_greedy.sh" "$log"
awk -v expected="$expected" -v count="$QROX_PREDICT" -v check="${QROX_COMPARE_KEEP_PCT:-0}" '
BEGIN {
    split(ENVIRON["QROX_LIVE_ROUTER"], modes, ",")
    split(ENVIRON["QROX_LIVE_ROUTER_TILE"], tiled, ",")
    copy_mode = ENVIRON["QROX_COMPARE_MTP_COPY"] + 0
    reuse = ENVIRON["QROX_COMPARE_REUSE_MIX"] + 0
    queue = ENVIRON["QROX_COMPARE_MTP_QUEUE"] + 0
    split(ENVIRON["QROX_MTP_QUEUE_LOCAL"], policy, ",")
    rows = ENVIRON["QROX_COMPARE_MTP_ROWS"] + 0
    split(ENVIRON["QROX_MTP_COARSE_ROWS"], limits, ",")
    guard = ENVIRON["QROX_COMPARE_EXPERT_GUARD"] + 0
    router = ENVIRON["QROX_COMPARE_MTP_ROUTER"] + 0
    head = ENVIRON["QROX_COMPARE_HEAD_COLUMNS"] == "2"
    split(ENVIRON["QROX_MTP_HEAD_MIX"], mix, ",")
    inputs = ENVIRON["QROX_COMPARE_MTP_INPUTS"] == "1"
    stream = ENVIRON["QROX_COMPARE_MTP_INPUTS"] == "4"
    split(ENVIRON["QROX_GDN_PAIR_ROWS"], stream_schedule, ",")
    compact = ENVIRON["QROX_COMPARE_MTP_INPUTS"] == "3"
    split(ENVIRON["QROX_MTP_COMPACT_PAIR"], compact_schedule, ",")
    residual = ENVIRON["QROX_COMPARE_MTP_INPUTS"] == "2"
    split(ENVIRON["QROX_MTP_TRIM_INPUTS"], trim, ",")
    split(ENVIRON["QROX_MTP_TRIM_RESIDUAL"], skip, ",")
    reject = ENVIRON["QROX_COMPARE_REJECT_PCT"] + 0
    split(ENVIRON["QROX_MTP_REJECT_PCT"], rejection, ",")
    split(ENVIRON["QROX_MTP_FIRST_PCT"], first, ",")
    split(ENVIRON["QROX_MTP_DEEP_KEEP_PCT"], floors, ",")
    split(ENVIRON["QROX_MTP_DRAFT"], depths, ",")
    split(ENVIRON["QROX_MTP_KEEP_PCT"], keep, ",")
    split(ENVIRON["QROX_MTP_PREFIX_PCT"], prefix, ",")
}
rows && /^mtp_coarse_prefix_rows=/ {
    if ($0 != "mtp_coarse_prefix_rows=" limits[runs+1]) bad = 1
    prefixes++
}
reuse && /^mix_reuse_hits=[1-9]/ { hits++ }
queue && /^mtp_queue_local=/ {
    split($2, singles, "=")
    split($3, pairs, "=")
    if ($1 != "mtp_queue_local=" policy[runs] || NF != 3) bad = 1
    if ((!policy[runs] && singles[2]) || (policy[runs] < 2 && pairs[2])) bad = 1
    policies++
}
queue && runs > 1 && /^mtp_expert_split=true calls=[1-9]/ { dispatches++ }
rows && /^mtp_head_rows=/ { split($1, scanned, "=") }
rows && /^mtp_expanded_steps=/ {
    if ($1 !~ /^mtp_expanded_steps=[0-9]+$/) bad = 1
    split($1, expanded, "=")
    expansions++
}
rows && /^mtp_tail_pruned=/ { split($1, pruned, "=") }
rows && /^mtp_calls=/ {
    split($1, attempts, "=")
    proposed = 0
}
rows && /^mtp_depth=/ {
    split($3, nproposal, "=")
    proposed += nproposal[2]
}
rows && /^mtp_committed=/ {
    steps = proposed + pruned[2]
    limit = limits[runs+1]
    if (!attempts[2] || steps < attempts[2] || expanded[2] > steps) bad = 1
    if ((limit == 248320 || !ENVIRON["QROX_COMPARE_ADAPT_ROWS"]) && expanded[2]) bad = 1
    minimum = limit * (steps - expanded[2]) + 248320 * expanded[2]
    if (scanned[2] < minimum || scanned[2] > 248320 * steps) bad = 1
    if (limit < 248320 && scanned[2] < 248320 * steps) reduced++
}
router == 1 && /^live_router_tile=/ {
    if ($0 != "live_router_tile=" (tiled[++tcnt] ? "true" : "false")) bad = 1
}
router == 1 && /^router_rows=/ { if ($3 != "router_bf16_layers=0") bad = 1 }
router == 1 && /^live_mix=/ { if ($2 != "live_router=true") bad = 1; rc++ }
router > 1 && /^live_mix=/ {
    if ($2 != "live_router=" (modes[++rc] ? "true" : "false")) bad = 1
}
reject && /^mtp_reject_pct=/ { if ($0 != "mtp_reject_pct=" rejection[++reject_count]) bad = 1 }
check == 6 && /^mtp_deep_keep_pct=/ { if ($0 != "mtp_deep_keep_pct=" floors[++fcdeep]) bad = 1 }
check == 6 && /^mtp_draft=/ { if ($0 != "mtp_draft=" depths[++dc]) bad = 1 }
check && /^mtp_keep_pct=/ { if ($0 != "mtp_keep_pct=" keep[++kc]) bad = 1 }
check && /^mtp_prefix_pct=/ { if ($0 != "mtp_prefix_pct=" prefix[++pc]) bad = 1 }
/^seq=0 ids=/ {
    if (++n == 1) ref = $0
    if ($0 != ref || split($0, ids, ",") != count) bad = 1
}
check == 5 && /^mtp_first_pct=/ { if ($0 != "mtp_first_pct=" first[++fc]) bad = 1 }
check == 5 && /^mtp_first_score=/ {
    split($1, score, "=")
    split($2, bypass, "=")
    split($3, hit, "=")
    if (score[2] < 0 || score[2] > 1 || bypass[2] !~ /^[01]$/ || hit[2] !~ /^[01]$/) bad = 1
    if (bypass[2]) { skipped++; missed += hit[2] }
    else { verified++; hits += hit[2] }
}
check == 5 && /^mtp_first_bypassed=/ {
    split($1, b, "=")
    if (skipped != b[2]+0) bad = 1
    bypass_reports++
}
check == 5 && /^mtp_calls=/ {
    split($1, c, "=")
    split($2, a, /[=\[,]/)
    if (verified + skipped != c[2]+0 || hits != a[3]+0) bad = 1
    printf "first_pct=%d verified=%d hits=%d bypassed=%d bypass_hits=%d\n", first[fc], verified, hits, skipped, missed
    score_reports++
    verified = skipped = hits = missed = 0
}
/^mtp_depth=/ {
    if (router && $1 == "mtp_depth=" router) routed++
    for (i=2; i<=NF; ++i) {
        split($i, kv, "=")
        if (kv[1] == "committed") committed += kv[2]
        if (kv[1] == "accepted") accepted += kv[2]
    }
}
/^mtp_outcome=/ {
    for (i=2; i<=NF; ++i) {
        split($i, kv, "=")
        if (kv[1] == "accepted") outcomes += kv[2]
    }
}
(copy_mode || check == 6) && /^mtp_calls=/ { split($1, neural_calls, "=") }
guard && /^mtp_expert_guard_cuts=/ {
    if (runs != 3 && runs != 6) bad = 1
    guarded[runs]++
}
/^mtp_expert_prefix=/ {
    split($1, ep, "=")
    split($2, ew, "=")
    split($3, ec, "=")
    split($4, et, "=")
    split($5, eb, "=")
    if (ep[2] < 1 || ep[2] > ew[2] || et[2] > ec[2]*ep[2]) bad = 1
    if (ep[2] == ew[2]) { prefix_calls += ec[2]; prefix_bytes += eb[2] }
}
/^mtp_expert_traffic_calls=/ {
    split($1, tc, "=")
    split($2, tu, "=")
    split($3, ts, "=")
    split($4, td, "=")
    if (td[2]+0 > ts[2]+0 || ts[2]+0 > tu[2]+0 || tc[2]+0 <= 0) bad = 1
    if ((copy_mode || check == 6) && tc[2]+0 != neural_calls[2]+direct_calls) bad = 1
    traffic = tc[2]+0
    unique = tu[2]+0
    if (prefix_calls != traffic || prefix_bytes != unique) bad = 1
    prefix_calls = prefix_bytes = 0
}
/^mtp_expert_width=/ {
    split($2, wc, "=")
    split($3, wu, "=")
    layers += wc[2]
    bytes += wu[2]
}
/^mtp_expert_split=/ {
    if (layers != 40 * traffic || bytes != unique) bad = 1
    layers = bytes = traffic = unique = 0
}
/^mtp_committed=/ {
    split($1, kv, "=")
    if (committed != kv[2] || accepted != outcomes) bad = 1
    committed = accepted = outcomes = 0
    reports++
}
head && /^head_mix_calls=/ {
    split($1, hc, "=")
    split($2, hs, "=")
    if (runs && (hc[2] <= 0 || hs[2] != 4 * hc[2] * mix[runs+1])) bad = 1
    if (runs) mixes++
}
(inputs || residual) && /^mtp_calls=/ { split($1, calls, "=") }
stream && /^gdn_pair_rows=/ {
    split($1, mode, "=")
    split($2, projections, "=")
    if (mode[2] != stream_schedule[++profiles] || (profiles > 1 && projections[2] <= 0)) bad = 1
}
compact && /^decode_live=2 / {
    split($2, tiles, "=")
    if (tiles[2] <= 0 || !runs || seen[runs+1]++) bad = 1
    paired++
}
compact && /^mtp_compact_blocks=/ {
    split($1, blocks, "=")
    if (!compact_schedule[runs] || !seen[runs] || blocks[2] != 40 * tiles[2]) bad = 1
    compact_runs++
}
residual && /^mtp_skipped_residuals=/ {
    split($1, omitted, "=")
    if (!skip[runs] || omitted[2] <= 0 || omitted[2] != 160 * calls[2]) bad = 1
    skips++
}
inputs && /^mtp_skipped_inputs=/ {
    split($1, omitted, "=")
    if (!trim[runs] || omitted[2] <= 0 || omitted[2] != 4 * calls[2]) bad = 1
    trims++
}
copy_mode && /^mtp_copy_wide=/ {
    test_round = runs == 2 || runs == 3 || runs == 5 || runs == 8
    wide = copy_mode == 3 ? runs > 0 : (copy_mode == 2 && test_round)
    if ($1 != "mtp_copy_wide=" (wide ? "true" : "false")) bad = 1
    modes_seen++
}
copy_mode && /^mtp_plan_first=/ {
    active = copy_mode == 3 && test_round
    split($2, dcalls, "=")
    direct_calls = dcalls[2]+0
    if ($1 != "mtp_plan_first=" (active ? "true" : "false") || (!active && direct_calls)) bad = 1
    plan_reports++
}
/^mtp_copy_min=/ {
    if (copy_mode) {
        if (copy_mode == 3 ? !runs : !test_round) bad = 1
        split($(NF-1), proposed_copy, "=")
        split($NF, accepted_copy, "=")
        if (accepted_copy[2]+0 > proposed_copy[2]+0) bad = 1
        copies++
    }
}
/^threads=/ { runs++ }
END {
    if (guard && (guarded[3] != 1 || guarded[6] != 1)) exit 1
    if (copy_mode && (copies != (copy_mode == 3 ? 8 : 4) || plan_reports != copies || modes_seen != 9)) exit 1
    if (reuse && hits != 4) exit 1
    if (queue && (policies != 9 || dispatches != 8)) exit 1
    if (rows && (prefixes != 8 || expansions != 8 || reduced != 4)) exit 1
    if (router == 1 && tcnt != 9) exit 1
    if (router && (routed != expected || rc != 9)) exit 1
    if (head && mixes != 8) exit 1
    if (stream && profiles != 9) exit 1
    if (compact && (compact_runs != 4 || paired != 8)) exit 1
    if (residual && skips != 4) exit 1
    if (inputs && trims != 4) exit 1
    if (reject && (check != 6 || reject_count != 9)) exit 1
    if (check == 6 && (dc != 9 || fcdeep != 9)) exit 1
    if (check == 5 && (fc != 9 || score_reports != expected || bypass_reports != expected)) exit 1
    if (traffic || layers || n != 9 || runs != 9 || reports != expected || (check && (kc != 9 || pc != 9)) || bad) exit 1
}
' "$log" || { echo "incomplete profile or greedy ID mismatch" >&2; exit 1; }
grep -E '^(gdn_pair_rows=|gdn_fixed_two=|gdn_conv_calls=|decode_live=|mtp_compact_blocks=|mtp_expert_guard_cuts=|mtp_expert_prefix=|mtp_expert_traffic_calls=|mtp_expert_width=|mtp_expert_phases=|mix_reuse_hits=|blocks=|mtp_expanded_steps=|mtp_queue_local=|mtp_expert_split=|mtp_join=|mtp_plan_first=|mtp_copy_wide=|mtp_copy_min=|mtp_coarse_prefix_rows=|mtp_head_rows=|mtp_skipped_residuals=|live_mix=|head_mix_calls=|mtp_skipped_inputs=|mtp_reject_pct=|mtp_first_pct=|mtp_prefix_pct=|mtp_deep_keep_pct=|mtp_keep_pct=|mtp_draft=|usage=decode |mtp_tail_skips=|mtp_tail_pruned=|mtp_calls=|mtp_depth=|mtp_outcome=|mtp_committed=|mtp_bypass_proposal_ms=|threads=)' "$log"
