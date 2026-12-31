#!/usr/bin/env bash
# Compare Rust greedy single-stream modes. Keep all prompt and output IDs private.
set -euo pipefail
if [[ $# != 2 ]]; then
    echo "usage: $0 model-00001.gguf prompt-token-ids.txt" >&2
    exit 2
fi
model=$1
prompt=$2
bin=${QROX_BIN:-target/release/qrox}
export QROX_THREADS=${QROX_THREADS:-32} QROX_PREDICT=${QROX_PREDICT:-128}
export QROX_MMAP_Q8=1
umask 077
dir=$(mktemp -d)
trap 'rm -rf "$dir"' EXIT
draft=${QROX_MTP:-$model}
compare_record=${QROX_COMPARE_MTP_RECORD:-0}
compare_key=${QROX_COMPARE_MTP_SHORT_KEY:-0}
compare_state=${QROX_COMPARE_GDN_STATE:-0}
compare_reject=${QROX_COMPARE_REJECT_HEAD:-0}
compare_gate=${QROX_COMPARE_GATE34:-0}
compare_shared=${QROX_COMPARE_MTP_SHARED:-0}
compare_pair=${QROX_COMPARE_MTP_PAIR_HEAD:-0}
compare_groups=${QROX_COMPARE_MTP_GROUP_SPLIT:-0}
compare_end=${QROX_COMPARE_MTP_END:-0}
compare_projection=${QROX_COMPARE_GDN_PROJECTION:-0}
compare_compact=${QROX_COMPARE_GDN_COMPACT:-0}
if [[ $compare_compact == 1 ]]; then compare_projection=1; fi
compare_wide=${QROX_COMPARE_GDN_WIDE:-0}
compare_panel=${QROX_COMPARE_MTP_PANEL:-0}
compare_backoff=${QROX_COMPARE_MTP_BACKOFF:-0}
compare_combined=${QROX_COMPARE_MTP_COMBINED:-0}
compare_join=${QROX_COMPARE_MTP_JOIN:-0}
compare_q6_two=${QROX_COMPARE_MTP_Q6_TWO:-0}
compare_mixed=${QROX_COMPARE_MTP_MIXED:-0}
compare_q8=${QROX_COMPARE_MTP_Q8:-0}
case "$compare_q8" in
    0) ;;
    tasks|zmm) compare_mixed=1 ;;
    *) echo 'QROX_COMPARE_MTP_Q8 expects tasks or zmm' >&2; exit 2 ;;
esac
if [[ $compare_mixed == 1 ]]; then compare_q6_two=1; fi
if [[ $compare_join == 1 || $compare_q6_two == 1 ]]; then compare_combined=1; fi
if [[ $compare_combined == 1 ]]; then
    compare_end=1
    compare_state=1
    compare_groups=1
fi
compare_mass=${QROX_COMPARE_MTP_MASS:-0}
compare_first_mass=${QROX_COMPARE_MTP_FIRST_MASS:-0}
compare_rate=${QROX_COMPARE_MTP_RATE:-0}
if [[ $compare_rate == 1 ]]; then
    (( QROX_PREDICT >= 32 )) || { echo 'MTP rate comparison requires at least 32 outputs' >&2; exit 2; }
    compare_first_mass=1
    compare_mass=1
fi
compare_copy=${QROX_COMPARE_MTP_COPY:-0}
compare_depth=${QROX_COMPARE_MTP_DEPTH:-0}
check_mtp=$compare_copy
if [[ $compare_depth == 1 ]]; then check_mtp=1; fi
if [[ $compare_mass == 1 || $compare_first_mass == 1 ]]; then check_mtp=1; fi
if [[ $compare_panel == 1 || $compare_wide == 1 || $compare_backoff == 1 || $compare_projection == 1 || $compare_end == 1 || $compare_groups == 1 || $compare_pair == 1 || $compare_shared == 1 || $compare_gate == 1 || $compare_reject == 1 || $compare_state == 1 || ${QROX_COMPARE_MTP_TAIL:-0} == 1 || $compare_key == 1 || $compare_record == 1 ]]; then
    check_mtp=1
fi
run_mode() (
    mode=$1
    if [[ $compare_copy == 1 ]]; then
        export QROX_MTP_COPY_MIN=0 QROX_MTP_END=1
        if [[ $mode == copy_tail5 ]]; then export QROX_MTP_COPY_MIN=2; fi
    fi
    unset QROX_MTP QROX_MTP_COARSE QROX_MTP_DRAFT
    export QROX_MTP_COST_GUARD=0 QROX_MTP_BACKOFF=0 QROX_MTP_ADAPTIVE=0 QROX_MTP_SHORT_KEY=0 QROX_MTP_HISTORY_TAIL=0 QROX_LOOKUP=0 QROX_DRAFT_ADAPTIVE=0
    if [[ $compare_rate == 1 ]]; then
        export QROX_MTP_SAVINGS=0 QROX_DRAFT_RATE=0 QROX_DRAFT_EARLY=1 QROX_MTP_END=1
        if [[ $mode == save_rate5 ]]; then export QROX_MTP_SAVINGS=1; fi
        if [[ $mode == *rate5 ]]; then export QROX_DRAFT_RATE=1; fi
    fi
    if [[ $check_mtp == 1 ]]; then
        unset QROX_MTP_FIRST_PCT QROX_MTP_PREFIX_PCT QROX_MTP_MIN_GAP QROX_MTP_TAIL_GAP QROX_MTP_FIRST_GAP
    fi
    if [[ $compare_end == 1 ]]; then
        export QROX_MTP_END=0 QROX_DFLASH_TAIL=0 QROX_DRAFT_TRACE=1
        if [[ $mode == mtp_end ]]; then export QROX_MTP_END=1; fi
    fi
    if [[ $compare_combined == 1 ]]; then
        export QROX_GDN_INPUT_PAIR=0 QROX_GDN_WINDOW6=0 QROX_MTP_JOIN=routed
        export QROX_MTP_Q6_TWO=off
        if [[ $compare_mixed == 1 ]]; then
            export QROX_SHARE_Q45=1 QROX_Q45_FOLD=1 QROX_Q45_TWO=0 QROX_Q45_SHARED_PLANES=0 QROX_Q45_COLUMNS=0
            case "$mode" in
                mtp_cut_q5two_pair_split) export QROX_Q45_TWO=1 ;;
                mtp_cut_q5planes_pair_split) export QROX_Q45_SHARED_PLANES=1 ;;
                mtp_cut_q5col_pair_split) export QROX_Q45_COLUMNS=1 ;;
            esac
        fi
        case "$mode" in
            mtp_cut_gate_pair_split) export QROX_MTP_Q6_TWO=gate ;;
            mtp_cut_down_pair_split) export QROX_MTP_Q6_TWO=down ;;
            mtp_cut_both_pair_split|mtp_cut_q8*_pair_split|mtp_cut_q5*_pair_split) export QROX_MTP_Q6_TWO=both ;;
        esac
        if [[ $mode == mtp_cut*pair_split || $mode == mtp_cut_window_split ]]; then
            export QROX_GDN_INPUT_PAIR=1
            if [[ $mode == mtp_cut_window_split ]]; then export QROX_GDN_WINDOW6=1; fi
        fi
        export QROX_MTP_REJECT_HEAD=0 QROX_MTP_PAIR_HEAD=0 QROX_MTP_SHARED_ROWS=0
        export QROX_TILED_HEAD=1 QROX_DRAFT_HEAD_COLUMNS=1 QROX_HEAD_PANEL6=0 QROX_HEAD_COARSE=0
        if [[ $mode == mtp_cut*split ]]; then export QROX_MTP_REJECT_HEAD=1; fi
        export QROX_MTP_SPLIT_TAIL=0
        if [[ $mode == mtp_cut_tail_split ]]; then export QROX_MTP_SPLIT_TAIL=1; fi
        if [[ $compare_join == 1 && $mode == mtp_cut*split ]]; then
            export QROX_GDN_INPUT_PAIR=1
            if [[ $mode == *shared_split ]]; then export QROX_MTP_JOIN=shared; fi
            if [[ $mode == *serial_split ]]; then export QROX_MTP_JOIN=serial; fi
            if [[ $mode == *local* ]]; then export QROX_MTP_SHARED_ROWS=2; fi
        fi
        if [[ $mode == mtp_* ]]; then export QROX_MTP_END=1; fi
    fi
    if [[ $compare_pair == 1 ]]; then
        export QROX_MTP_PAIR_HEAD=0 QROX_HEAD_PANEL6=0 QROX_HEAD_COARSE=0
        if [[ $mode == pair* ]]; then export QROX_MTP_PAIR_HEAD="${mode:4:3}"; fi
    fi
    case $mode in
        pair256x1|pair512x1|verify[12345]|reject[12345]|gate[23])
            export QROX_MTP="$draft" QROX_MTP_COARSE=2 QROX_MTP_DRAFT="${mode: -1}"
            export QROX_DRAFT_TRACE=1 QROX_DRAFT_HEAD_COLUMNS=1 QROX_MTP_REJECT_HEAD=0
            if [[ $compare_gate == 1 ]]; then
                export QROX_LIVE_MIX=1 QROX_LIVE_COLUMNS=1 QROX_LIVE_GDN=1 QROX_LIVE_QSA=1
                export QROX_LIVE_ROUTER=1 QROX_LIVE_PLE=1 QROX_FUSE_GATE34=0
                if [[ $mode == gate* ]]; then export QROX_FUSE_GATE34=1; fi
            fi
            if [[ $mode == reject* ]]; then export QROX_MTP_REJECT_HEAD=1; fi ;;
        depth[12345]|copy_tail5|first_mass1|first_mass5|rate5|save_rate5|mass5|adaptive5|cost5|backoff5|copy[34]|direct[34])
            export QROX_MTP="$draft" QROX_MTP_COARSE=2 QROX_MTP_DRAFT="${mode: -1}"
            export QROX_LIVE_MIX=1 QROX_LIVE_COLUMNS=1 QROX_LIVE_GDN=1 QROX_LIVE_QSA=1
            export QROX_LIVE_ROUTER=1 QROX_LIVE_PLE=1 QROX_BORROW_PAIR=1 QROX_FUSE_GATE2=1
            export QROX_GDN_PREFIX=1 QROX_DRAFT_TRACE=1
            if [[ $compare_wide == 1 ]]; then
                export QROX_Q8_TAIL_ROWS=0 QROX_GDN_PAIR_ROWS=0
                if [[ $mode == copy* ]]; then export QROX_GDN_PREFIX=0; fi
            fi
            if [[ $mode == first_mass[15] || $mode == *rate5 ]]; then export QROX_MTP_FIRST_PCT=${QROX_MASS_PCT:-40}; fi
            if [[ $mode == mass5 || $mode == first_mass5 || $mode == *rate5 ]]; then
                export QROX_MTP_PREFIX_PCT=$tail_pct
            fi
            if [[ $mode == cost5 ]]; then export QROX_MTP_COST_GUARD=1; fi
            if [[ $mode == adaptive5 ]]; then export QROX_MTP_ADAPTIVE=1; fi
            if [[ $mode == cost5 || $mode == backoff5 ]]; then export QROX_MTP_BACKOFF=1; fi ;;
        mtp_full3|mtp_keep3|mtp_prune3)
            export QROX_MTP="$draft" QROX_MTP_COARSE=2 QROX_MTP_DRAFT=3
            if [[ $mode != mtp_full3 ]]; then export QROX_MTP_MIN_GAP=0.01; fi
            if [[ $mode == mtp_prune3 ]]; then export QROX_MTP_TAIL_GAP=0.01; fi ;;
        mtp|mtp_panel*|mtp_proj*|mtp_end|mtp_prefix|mtp_copy|mtp_experts|mtp_split|mtp_half_split|mtp_quarter_split|mtp_stack_split|mtp_cut*split|mtp_rows|mtp_rows_local|mtp_rows_local_split|mtp_fixed|mtp_fixed_split|seed|seed_short|record_*|hybrid*) export QROX_MTP="$draft" QROX_MTP_COARSE=2 QROX_MTP_DRAFT=1 ;;
    esac
    case $mode in
        mtp_experts|mtp_split|mtp_half_split|mtp_quarter_split|mtp_stack_split|mtp_cut*split|mtp_rows|mtp_rows_local|mtp_rows_local_split|mtp_fixed|mtp_fixed_split)
            export QROX_PROFILE_MTP_EXPERTS=1 QROX_MTP_SPLIT=0 QROX_MTP_GROUP_SPLIT=0 QROX_MTP_STACK_PAIR=0
            if [[ $mode == mtp_stack_split || $mode == mtp_cut*split ]]; then export QROX_MTP_GROUP_SPLIT=4 QROX_MTP_STACK_PAIR=1; fi
            if [[ $mode == mtp_half_split ]]; then export QROX_MTP_GROUP_SPLIT=2; fi
            if [[ $mode == mtp_quarter_split ]]; then export QROX_MTP_GROUP_SPLIT=4; fi
            if [[ $compare_shared == 1 ]]; then
                export QROX_MTP_SHARED_ROWS=0
                if [[ $mode == mtp_rows* ]]; then export QROX_MTP_SHARED_ROWS=1; fi
                if [[ $mode == mtp_rows_local* ]]; then export QROX_MTP_SHARED_ROWS=2; fi
            fi
            if [[ $mode == mtp*split ]]; then export QROX_MTP_SPLIT=1; fi ;;
        mtp_copy|mtp_prefix)
            export QROX_PROFILE_GDN_PAIR=1 QROX_GDN_PAIR_ROWS=0 QROX_GDN_PREFIX=0
            if [[ $mode == mtp_prefix ]]; then export QROX_GDN_PREFIX=1; fi ;;
    esac
    if [[ $compare_panel == 1 ]]; then
        export QROX_LIVE_GDN=1 QROX_PROFILE_GDN_PAIR=1 QROX_GDN_PREFIX=0
        export QROX_GDN_PANEL6=0 QROX_GDN_OUT16=0 QROX_GDN_PANEL2_ROWS=16 QROX_GDN_PANEL2_LANES=0
        if [[ $mode == mtp_panel16 || $mode == mtp_panel_lane ]]; then
            export QROX_GDN_PANEL6=1 QROX_GDN_OUT16=1
            if [[ $mode == mtp_panel_lane ]]; then export QROX_GDN_PANEL2_LANES=1; fi
        fi
    fi
    if [[ $compare_projection == 1 ]]; then
        export QROX_Q8_TAIL_ROWS=0 QROX_PROFILE_GDN_PAIR=1 QROX_GDN_PAIR_ROWS=0 QROX_GDN_PREFIX=1
        if [[ $mode == mtp_proj* ]]; then export QROX_GDN_PAIR_ROWS=${mode#mtp_proj}; fi
    fi
    if [[ $compare_state == 1 ]]; then
        export QROX_PROFILE_GDN_PAIR=1 QROX_GDN_PAIR_ROWS=0 QROX_GDN_PREFIX=1 QROX_GDN_FIXED_TWO=0
        if [[ $mode == mtp_fixed* || ( $compare_combined == 1 && $mode == mtp_*split ) ]]; then export QROX_GDN_FIXED_TWO=1; fi
    fi
    case $mode in seed|seed_short|record_*|hybrid*) export QROX_MTP_HISTORY_TAIL=1 ;; esac
    if [[ $compare_record == 1 || $compare_key == 1 ]]; then
        export QROX_MTP_RECORD=0 QROX_RECORDS=0
    fi
    case $mode in seed_short|record_*) export QROX_MTP_SHORT_KEY=1 ;; esac
    case $mode in record_first|record_both|record_first_wide|record_both_wide) export QROX_RECORDS=1 ;; esac
    case $mode in record_seed|record_both|record_both_wide) export QROX_MTP_RECORD=1 ;; esac
    case $mode in lookup*|hybrid*) export QROX_LOOKUP=1 ;; esac
    case $mode in *_wide) export QROX_DRAFT_ADAPTIVE=1 ;; esac
    if [[ $compare_depth == 1 ]]; then
        export QROX_MTP_END=0 QROX_MTP_COPY_MIN=0 QROX_MTP_REJECT_HEAD=0
    fi
    if [[ $compare_q8 != 0 ]]; then
        export QROX_Q8_TASKS=2 QROX_GDN_PAIR_ROWS=0 QROX_Q8_TAIL_ROWS=0
        if [[ $mode =~ ^mtp_cut_q8tasks([148])_pair_split$ ]]; then export QROX_Q8_TASKS=${BASH_REMATCH[1]}; fi
        if [[ $mode =~ ^mtp_cut_q8zmm(8[124])_pair_split$ ]]; then export QROX_GDN_PAIR_ROWS=${BASH_REMATCH[1]}; fi
    fi
    "$bin" "$model" --generate "$prompt" > "$dir/log"
    if [[ $compare_q8 != 0 ]]; then
        grep -x "q8_tasks=$QROX_Q8_TASKS" "$dir/log"
        if [[ $mode == mtp* ]]; then
            calls=$(awk -F'[= ]' '/^mtp_calls=/{print $2}' "$dir/log")
            (( calls > 0 ))
            grep -q "^gdn_pair_rows=$QROX_GDN_PAIR_ROWS input_calls=$((30*calls)) output_calls=$((30*calls)) direct_calls=$((60*calls)) " "$dir/log"
        fi
    fi
    grep '^seq=0 ids=' "$dir/log" > "$dir/out"
    [[ $(wc -l < "$dir/out") -eq 1 ]]
    if [[ $compare_mixed == 1 ]]; then
        grep -qx 'q45_fold=true' "$dir/log" || { echo 'Mixed comparison requires VNNI Q45 folding' >&2; exit 1; }
        for feature in TWO SHARED_PLANES COLUMNS; do
            var="QROX_Q45_$feature"
            on=false
            if [[ ${!var} == 1 ]]; then on=true; fi
            key=$(printf '%s' "$feature" | tr '[:upper:]' '[:lower:]')
            grep -x "q45_$key=$on" "$dir/log"
        done
    fi
    if [[ $mode == copy_tail5 ]]; then grep -q '^mtp_copy_min=2 ' "$dir/log"; fi
    if [[ $check_mtp == 1 ]]; then
        if [[ $compare_key == 1 || $compare_record == 1 ]]; then
            history=false
            short=false
            case $mode in seed|seed_short|record_*) history=true ;; esac
            case $mode in seed_short|record_*) short=true ;; esac
            grep -qx "mtp_history_tail=$history mtp_short_key=$short" "$dir/log" || {
                echo "mode=$mode unexpected history configuration" >&2
                exit 1
            }
        fi
        if [[ $compare_first_mass == 1 ]]; then
            grep -qx "mtp_first_pct=${QROX_MTP_FIRST_PCT:-0}" "$dir/log" || exit 1
            if [[ -n ${QROX_MTP_DRAFT:-} ]]; then
                grep -Eq '^mtp_first_bypassed=[0-9]+$' "$dir/log" || exit 1
            fi
        fi
        if [[ $compare_rate == 1 ]]; then
            if [[ $mode == *rate5 ]]; then
                expected=false
                if [[ $mode == save_rate5 ]]; then expected=true; fi
                grep -q "^mtp_savings=$expected " "$dir/log"
                grep -Eq '^draft_rate_pauses=[0-9]+$' "$dir/log"
                grep -Eq '^draft_early_pauses=[0-9]+$' "$dir/log"
            elif grep -q '^draft_rate_pauses=' "$dir/log"; then
                echo "mode=$mode unexpected rate control" >&2
                exit 1
            fi
            if [[ -n ${QROX_MTP_DRAFT:-} ]]; then
                grep -Eq '^mtp_bypass_proposal_ms=[0-9]+[.][0-9]+ mtp_bypass_decode_ms=[0-9]+[.][0-9]+$' "$dir/log"
            fi
        fi
        if [[ $compare_mass == 1 ]]; then
            grep -qx "mtp_prefix_pct=${QROX_MTP_PREFIX_PCT:-0}" "$dir/log" || exit 1
        fi
        grep -qx "mtp_draft=${QROX_MTP_DRAFT:-0}" "$dir/log" || {
            echo "mode=$mode unexpected MTP depth" >&2
            exit 1
        }
        if [[ -n ${QROX_MTP_DRAFT:-} ]]; then
            if [[ $compare_end == 1 ]]; then
                expected='false calls=0'
                if [[ $mode == mtp_end || ( $compare_combined == 1 && $mode == mtp_* ) ]]; then expected='true calls=[1-9][0-9]*'; fi
                grep -Eq "^mtp_end=$expected$" "$dir/log" || {
                    echo "mode=$mode unexpected MTP end-pass count" >&2
                    exit 1
                }
            fi
            if [[ $compare_record == 1 ]]; then
                wide=false
                case $mode in *_wide) wide=true ;; esac
                record=false
                first=false
                case $mode in record_seed|record_both|record_both_wide) record=true ;; esac
                case $mode in record_first|record_both|record_first_wide|record_both_wide) first=true ;; esac
                grep -qx "draft_adaptive=$wide" "$dir/log" &&
                    grep -Eq "^mtp_record=$record hits=[0-9]+$" "$dir/log" &&
                    grep -qx "example=false records=$first columns=false" "$dir/log" || {
                    echo "mode=$mode unexpected record configuration" >&2
                    exit 1
                }
            fi
            calls='[1-9]'
            if [[ $compare_end == 1 && $mode == mtp && $QROX_PREDICT -le 6 ]]; then calls=0; fi
            grep -Eq "^mtp_calls=$calls" "$dir/log" && grep -q 'mtp_coarse_bits=2' "$dir/log" &&
                grep -Eq '^mtp_tail_pruned=[0-9]+$' "$dir/log" || {
                echo "mode=$mode missing MTP counters or coarse head" >&2
                exit 1
            }
        fi
    fi
    if [[ $mode == warmup ]]; then
        mv "$dir/out" "$dir/ref"
        exit 0
    fi
    if ! cmp -s "$dir/ref" "$dir/out"; then
        echo "mode=$mode output IDs differ from Rust greedy" >&2
        exit 1
    fi
    if [[ $mode == direct[34] || $mode == copy[34] ]]; then
        expected=false
        if [[ $mode == direct* ]]; then expected=true; fi
        grep -q " gdn_prefix=$expected$" "$dir/log"
        grep '^mtp_calls=' "$dir/log" | cut -d']' -f1 > "$dir/counts"
        ref="$dir/accepted-$QROX_MTP_DRAFT"
        if [[ ! -f $ref ]]; then cp "$dir/counts" "$ref"; fi
        cmp -s "$ref" "$dir/counts" || { echo "mode=$mode MTP acceptance changed" >&2; exit 1; }
    fi
    if [[ $mode == pair* || $mode == verify* || $mode == reject* || $mode == gate* ]]; then
        if [[ $mode == gate* ]]; then
            grep -Eq '^fuse_gate34_calls=[1-9]' "$dir/log" || {
                echo "mode=$mode fused gate not exercised" >&2
                exit 1
            }
        fi
        if [[ $mode == pair* ]]; then
            grep -qx "mtp_pair_head=$QROX_MTP_PAIR_HEAD" "$dir/log" || exit 1
        fi
        width=$((QROX_MTP_DRAFT + 1))
        # Full verification uses the normal six-column head for depths 4/5.
        expected_calls='[1-9]'
        if [[ $mode == verify[45] ]]; then expected_calls=0; fi
        grep -Eq "^trimmed_head_width=$width calls=$expected_calls" "$dir/log" || {
            echo "mode=$mode missing verifier width $width" >&2
            exit 1
        }
        if [[ $mode == reject* ]]; then
            grep -Eq '^reject_head_calls=[0-9]+ skipped_rows=[0-9]+$' "$dir/log" || exit 1
        fi
        grep '^mtp_calls=' "$dir/log" | cut -d' ' -f1-6 > "$dir/accepted"
        ref="$dir/accepted-$width"
        if [[ ! -f $ref ]]; then cp "$dir/accepted" "$ref"; fi
        cmp -s "$ref" "$dir/accepted" || { echo "mode=$mode MTP acceptance changed" >&2; exit 1; }
    fi
    if [[ $mode == mtp_copy || $mode == mtp_prefix || $mode == mtp_proj* ]]; then
        awk -v prefix="$QROX_GDN_PREFIX" -v rows="$QROX_GDN_PAIR_ROWS" '
            $1 == "gdn_pair_rows=" rows {
                split($2, i, "=")
                split($3, o, "=")
                split($4, d, "=")
                ok = (i[2] > 0 && o[2] == i[2] && d[1] == "direct_calls" && d[2] == prefix * (i[2] + o[2]))
            }
            END {exit !ok}
        ' "$dir/log" || { echo "mode=$mode GDN path not exercised" >&2; exit 1; }
    fi
    if [[ $mode == cost5 ]]; then grep -E "^mtp_cost_cuts=[0-9]+$" "$dir/log"; fi
    if [[ $mode == cost5 || $mode == backoff5 ]]; then
        grep -Eq '^mtp_backoff_calls=\[[1-9]' "$dir/log" || {
            echo "missing MTP backoff verification counts" >&2
            exit 1
        }
    fi
    if [[ $mode == mtp_panel* ]]; then
        grep -Eq '^gdn_pair_rows=.* input_calls=[1-9][0-9]* output_calls=[1-9]' "$dir/log"
    fi
    if [[ $compare_combined == 1 && $mode == mtp* ]]; then
        grep -Eq '^trimmed_head_width=2 calls=[1-9]' "$dir/log" || {
            echo "mode=$mode missing two-column verification" >&2
            exit 1
        }
    fi
    if [[ $mode == mtp_panel_raw ]]; then
        grep 'gdn_out16=false gdn_panel6=false$' "$dir/log"
    elif [[ $mode == mtp_panel* ]]; then
        lanes=false
        if [[ $mode == mtp_panel_lane ]]; then lanes=true; fi
        grep 'gdn_out16=true gdn_panel6=true$' "$dir/log"
        grep -E '^gdn16_pack_ms=.* gdn16_bytes=[1-9]' "$dir/log"
        grep -x 'gdn_panel2_rows=16' "$dir/log"
        grep -x "gdn_panel2_lanes=$lanes" "$dir/log"
    fi
    if [[ $mode == mtp_proj* || $mode == mtp_panel* ]]; then
        grep '^mtp_calls=' "$dir/log" | cut -d']' -f1 > "$dir/projection"
        if [[ ! -f $dir/base_projection ]]; then cp "$dir/projection" "$dir/base_projection"; fi
        cmp "$dir/base_projection" "$dir/projection"
    fi
    if [[ $mode == mtp_experts || $mode == mtp*split || $mode == mtp_fixed* || $mode == mtp_rows* ]]; then
        if [[ $compare_shared == 1 ]]; then
            fused=Off
            if [[ $mode == mtp_rows* ]]; then fused=Parallel; fi
            if [[ $mode == mtp_rows_local* ]]; then fused=Local; fi
            grep -E "^mtp_shared_rows=$fused calls=[1-9]" "$dir/log" | cut -d' ' -f2 > "$dir/shared" || {
                echo "mode=$mode missing shared Expert calls" >&2
                exit 1
            }
            grep '^mtp_calls=' "$dir/log" | cut -d']' -f1 >> "$dir/shared"
            if [[ ! -f $dir/base_shared ]]; then cp "$dir/shared" "$dir/base_shared"; fi
            cmp -s "$dir/base_shared" "$dir/shared" || { echo "mode=$mode shared calls or MTP acceptance changed" >&2; exit 1; }
        fi
        if [[ $compare_state == 1 ]]; then
            fixed=false
            if [[ $mode == mtp_fixed* || ( $compare_combined == 1 && $mode == mtp_*split ) ]]; then fixed=true; fi
            calls=$(awk -F'[= ]' '/^mtp_calls=/{print $2}' "$dir/log")
            grep -q "^gdn_fixed_two=$fixed state_calls=$((30 * calls)) " "$dir/log" || {
                echo "mode=$mode unexpected GDN state path or count" >&2
                exit 1
            }
        fi
        expected=false
        if [[ $mode == mtp*split ]]; then expected=true; fi
        # Compare the route counts too. Changes in the proposal stream
        # would otherwise mask a dispatch regression behind the same IDs.
        grep -E "^mtp_expert_split=$expected calls=[1-9][0-9]* routes=[1-9][0-9]* groups=[1-9][0-9]* singletons=[1-9]" "$dir/log" \
            | cut -d' ' -f2-5 > "$dir/routes" || { echo "mode=$mode no singleton jobs measured" >&2; exit 1; }
        if [[ $mode == mtp_cut*split ]]; then
            pair=false
            window=false
            if [[ $QROX_GDN_INPUT_PAIR == 1 ]]; then pair=true; fi
            if [[ $QROX_GDN_WINDOW6 == 1 ]]; then window=true; fi
            grep -qx "gdn_input_pair=$pair" "$dir/log"
            grep -qx "gdn_window6=$window" "$dir/log"
            grep -q "^gdn_conv_calls=$((30 * calls)) " "$dir/log" || {
                echo "mode=$mode unexpected GDN convolution count" >&2
                exit 1
            }
            if [[ $compare_join == 1 ]]; then
                rows=Off
                if [[ $QROX_MTP_SHARED_ROWS == 2 ]]; then rows=Local; fi
                grep -q "^mtp_shared_rows=$rows calls=$((40 * calls)) " "$dir/log"
                awk -F'[= ]' -v order="$QROX_MTP_JOIN" -v n="$((40 * calls))" '
                    /^mtp_join=/ && tolower($2)==order && $4==n && $6>0 && NF==12 &&
                    $8<=n && $10+$12<=$6+0.02 &&
                    (order!="serial" || ($8==n && $12==0)) {ok=1}
                    END {exit !ok}' "$dir/log" || {
                    echo "mode=$mode missing or inconsistent Expert join timings" >&2
                    exit 1
                }
            fi
            # All drafts may be accepted, in which case no rows can be skipped.
            grep -Eq '^reject_head_calls=[0-9]+ skipped_rows=[0-9]+$' "$dir/log"
        fi
        if [[ $compare_groups == 1 ]]; then
            stack=false
            if [[ $mode == mtp_stack_split || $mode == mtp_cut*split ]]; then stack=true; fi
            grep -qx "mtp_stack_pair=$stack" "$dir/log"
            if [[ $compare_q6_two == 1 ]]; then
                gate=false down=false
                case "$QROX_MTP_Q6_TWO" in gate|both) gate=true ;; esac
                case "$QROX_MTP_Q6_TWO" in down|both) down=true ;; esac
                grep -qx "mtp_q6_two_gate=$gate down=$down" "$dir/log"
            fi
            grep -Eq "^mtp_group_split=$QROX_MTP_GROUP_SPLIT multi_groups=[1-9]" "$dir/log" || {
                echo "mode=$mode missing multi-position Expert groups" >&2
                exit 1
            }
            grep '^mtp_calls=' "$dir/log" | cut -d']' -f1 >> "$dir/routes"
        fi
        if [[ ! -f $dir/first ]]; then cp "$dir/routes" "$dir/first"; fi
        cmp -s "$dir/first" "$dir/routes" || { echo "mode=$mode Expert counts changed" >&2; exit 1; }
    fi
    echo "mode=$mode ids_equal=true"
    grep -E '^(usage=decode |threads=|fuse_gate34_calls=|reject_head_calls=|trimmed_head_width=|gdn_conv_calls=|gdn_fixed_two=|gdn_pair_rows=|blocks=|lookup |draft_(rate_pauses=|early_pauses=|first_tokens=)|mtp_(copy_min=|q6_two_gate=|savings=|bypass_proposal_ms=|first_pct=|first_bypassed=|prefix_pct=|join=|stack_pair=|backoff_calls=|end=|group_split=|pair_head=|record=|tail_pruned=|gap_saved_steps=|shared_rows=|expert_split=|expert_width=|expert_traffic_calls=|calls=|outcome=|committed=|head_rows=|coarse_pack_ms=))' "$dir/log"
)
tail_pct=${QROX_MASS_PCT:-50}
run_mode warmup
if [[ $compare_depth == 1 ]]; then
    for mode in plain depth1 depth2 depth3 depth4 depth5 depth5 depth4 depth3 depth2 depth1 plain; do
        run_mode "$mode"
        if [[ $mode == depth* ]]; then
            # Every fixed-depth proposal must be accounted for, including rejected suffixes.
            awk -v depth="${mode: -1}" '
                /^mtp_outcome=/ {
                    split($2, c, "=")
                    split($3, p, "=")
                    calls += c[2]
                    proposed += p[2]
                }
                /^mtp_calls=/ {split($1, a, "="); total=a[2]}
                END {exit !(calls > 0 && calls == total && proposed == depth * calls)}
            ' "$dir/log" || { echo "mode=$mode incomplete fixed-depth profile" >&2; exit 1; }
        fi
    done
    exit 0
fi
if [[ $compare_copy == 1 ]]; then
    for mode in plain seed depth5 copy_tail5 copy_tail5 depth5 seed plain; do
        run_mode "$mode"
    done
    exit 0
fi
if [[ $compare_first_mass == 1 && $compare_mass == 1 ]]; then
    tail_pct=${QROX_TAIL_PCT:-80}
    [[ ${QROX_MASS_PCT:-40} =~ ^([1-9][0-9]?|100)$ && $tail_pct =~ ^([1-9][0-9]?|100)$ ]] || exit 2
    modes=(plain depth1 first_mass1 mass5 first_mass5 first_mass5 mass5 first_mass1 depth1 plain)
    if [[ $compare_rate == 1 ]]; then
        modes=(plain first_mass5 rate5 save_rate5 save_rate5 rate5 first_mass5 plain)
    fi
    for mode in "${modes[@]}"; do
        run_mode "$mode"
    done
    exit 0
fi
if [[ $compare_first_mass == 1 ]]; then
    [[ ${QROX_MASS_PCT:-40} =~ ^([1-9][0-9]?|100)$ ]] || exit 2
    for mode in plain depth1 first_mass1 first_mass1 depth1 plain; do
        run_mode "$mode"
    done
    exit 0
fi
if [[ $compare_mass == 1 ]]; then
    [[ ${QROX_MASS_PCT:-50} =~ ^([1-9][0-9]?|100)$ ]] || exit 2
    for mode in plain depth1 depth5 mass5 mass5 depth5 depth1 plain; do
        run_mode "$mode"
    done
    exit 0
fi
if [[ $compare_join == 1 ]]; then
    for mode in plain mtp mtp_cut_pair_split mtp_cut_tail_split mtp_cut_shared_split mtp_cut_serial_split \
                mtp_cut_local_split mtp_cut_local_shared_split mtp_cut_local_shared_split \
                mtp_cut_local_split mtp_cut_serial_split mtp_cut_shared_split mtp_cut_tail_split mtp_cut_pair_split mtp plain; do
        run_mode "$mode"
    done
    exit 0
fi
if [[ $compare_q8 != 0 ]]; then
    variants=(1 4 8 8 4 1)
    if [[ $compare_q8 == zmm ]]; then variants=(81 82 84 84 82 81); fi
    for mode in plain mtp mtp_cut_both_pair_split; do run_mode "$mode"; done
    for v in "${variants[@]}"; do run_mode "mtp_cut_q8${compare_q8}${v}_pair_split"; done
    for mode in mtp_cut_both_pair_split mtp plain; do run_mode "$mode"; done
    exit 0
fi
if [[ $compare_mixed == 1 ]]; then
    for mode in plain mtp mtp_cut_both_pair_split mtp_cut_q5two_pair_split \
                mtp_cut_q5planes_pair_split mtp_cut_q5col_pair_split mtp_cut_q5col_pair_split \
                mtp_cut_q5planes_pair_split mtp_cut_q5two_pair_split mtp_cut_both_pair_split mtp plain; do
        run_mode "$mode"
    done
    exit 0
fi
if [[ $compare_q6_two == 1 ]]; then
    for mode in plain mtp mtp_cut_pair_split mtp_cut_gate_pair_split \
                mtp_cut_down_pair_split mtp_cut_both_pair_split mtp_cut_both_pair_split \
                mtp_cut_down_pair_split mtp_cut_gate_pair_split mtp_cut_pair_split mtp plain; do
        run_mode "$mode"
    done
    exit 0
fi
if [[ $compare_combined == 1 ]]; then
    for mode in plain mtp mtp_experts mtp_stack_split mtp_cut_split \
                mtp_cut_pair_split mtp_cut_window_split mtp_cut_window_split mtp_cut_pair_split \
                mtp_cut_split mtp_stack_split mtp_experts mtp plain; do
        run_mode "$mode"
    done
    exit 0
fi
if [[ $compare_panel == 1 ]]; then
    for mode in plain mtp_panel_raw mtp_panel16 mtp_panel_lane mtp_panel_lane mtp_panel16 mtp_panel_raw plain; do
        run_mode "$mode"
    done
    exit 0
fi
if [[ $compare_wide == 1 ]]; then
    for mode in plain depth1 copy3 direct3 copy4 direct4 direct4 copy4 direct3 copy3 depth1 plain; do
        run_mode "$mode"
    done
    exit 0
fi
if [[ $compare_backoff == 1 ]]; then
    for mode in plain depth1 depth3 adaptive5 backoff5 cost5 cost5 backoff5 adaptive5 depth3 depth1 plain; do
        run_mode "$mode"
    done
    exit 0
fi
if [[ $compare_projection == 1 ]]; then
    layouts=(0 256 512 513 514 8)
    if [[ $compare_compact == 1 ]]; then layouts=(0 71 72 74); fi
    run_mode plain
    for layout in "${layouts[@]}"; do run_mode "mtp_proj$layout"; done
    for ((i=${#layouts[@]}-1; i>=0; i--)); do run_mode "mtp_proj${layouts[i]}"; done
    run_mode plain
    exit 0
fi
if [[ $compare_end == 1 ]]; then
    for mode in plain mtp mtp_end mtp_end mtp plain; do
        run_mode "$mode"
    done
    exit 0
fi
if [[ $compare_groups == 1 ]]; then
    for mode in plain mtp_experts mtp_split mtp_half_split mtp_quarter_split mtp_stack_split \
                mtp_stack_split mtp_quarter_split mtp_half_split mtp_split mtp_experts plain; do
        run_mode "$mode"
    done
    exit 0
fi
if [[ $compare_pair == 1 ]]; then
    for mode in plain verify1 pair256x1 pair512x1 pair512x1 pair256x1 verify1 plain; do
        run_mode "$mode"
    done
    exit 0
fi
if [[ $compare_shared == 1 ]]; then
    for mode in plain mtp_experts mtp_rows mtp_rows_local mtp_rows_local_split mtp_split \
                mtp_split mtp_rows_local_split mtp_rows_local mtp_rows mtp_experts plain; do
        run_mode "$mode"
    done
    exit 0
fi
if [[ $compare_gate == 1 ]]; then
    for mode in plain verify1 verify2 gate2 verify3 gate3 gate3 verify3 gate2 verify2 verify1 plain; do
        run_mode "$mode"
    done
    exit 0
fi
if [[ $compare_reject == 1 ]]; then
    for mode in plain verify1 reject1 verify2 reject2 verify3 reject3 \
                verify4 reject4 verify5 reject5 reject5 verify5 reject4 verify4 \
                reject3 verify3 reject2 verify2 reject1 verify1 plain; do
        run_mode "$mode"
    done
    exit 0
fi
if [[ $compare_state == 1 ]]; then
    for mode in plain mtp_experts mtp_fixed mtp_fixed_split mtp_split \
                mtp_split mtp_fixed_split mtp_fixed mtp_experts plain; do
        run_mode "$mode"
    done
    exit 0
fi
if [[ $compare_record == 1 ]]; then
    for mode in plain mtp seed_short record_seed record_first record_both record_first_wide record_both_wide \
                record_both_wide record_first_wide record_both record_first record_seed seed_short mtp plain; do
        run_mode "$mode"
    done
    exit 0
fi
if [[ ${QROX_COMPARE_MTP_SHORT_KEY:-0} == 1 ]]; then
    for mode in plain mtp seed seed_short seed_short seed mtp plain; do
        run_mode "$mode"
    done
    exit 0
fi
if [[ ${QROX_COMPARE_MTP_TAIL:-0} == 1 ]]; then
    for mode in plain mtp mtp_full3 mtp_keep3 mtp_prune3 \
                mtp_prune3 mtp_keep3 mtp_full3 mtp plain; do
        run_mode "$mode"
    done
    exit 0
fi
if [[ ${QROX_COMPARE_MTP_EXPERTS:-0} == 1 ]]; then
    for mode in plain mtp_experts mtp_split mtp_split mtp_experts plain; do
        run_mode "$mode"
    done
    exit 0
fi
if [[ ${QROX_COMPARE_GDN_PREFIX:-0} == 1 ]]; then
    for mode in plain mtp_copy mtp_prefix mtp_prefix mtp_copy plain; do
        run_mode "$mode"
    done
    exit 0
fi
for mode in plain mtp seed lookup hybrid lookup_wide hybrid_wide \
            hybrid_wide lookup_wide hybrid lookup seed mtp plain; do
    run_mode "$mode"
done
