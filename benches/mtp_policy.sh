#!/usr/bin/env bash
# Compare two first,extend,keep policies in one loaded model.
# QROX_COMPARE_CAP=2..5, run or probe keeps policy A and varies only the draft cap.
set -euo pipefail
umask 077
model=${1:?first GGUF shard}
prompt=${2:?prompt IDs}
export QROX_EXPECT_IDS=${3:?llama.cpp greedy output IDs}
export QROX_PREDICT=$(awk '{n+=NF} END {print n+0}' "$QROX_EXPECT_IDS")
((QROX_PREDICT >= 2))
a=${4:-0,95,80}
b=${5:-0,95,55}
if [[ -n ${QROX_COMPARE_CAP:-} ]]; then
    [[ ${QROX_POLICY_CAP:-5} =~ ^[2-5]$ && ${QROX_COMPARE_PAIR_TUNE:-0} == 0 ]] || exit 2
    if [[ $QROX_COMPARE_CAP == run || $QROX_COMPARE_CAP == probe ]]; then
        (( ${QROX_POLICY_CAP:-5} >= 3 )) || exit 2
        export QROX_MTP_RUN_CAP=0,1,0,1,1,0
        if [[ $QROX_COMPARE_CAP == probe ]]; then
            export QROX_MTP_PROBE_PCT=0,98,0,98,98,0
        fi
    else
        [[ $QROX_COMPARE_CAP =~ ^[2-5]$ ]] || exit 2
        export QROX_MTP_RUN_CAP=0
    fi
    b=$a
elif [[ ${QROX_COMPARE_PAIR_TUNE:-0} == 1 ]]; then
    b=$a
    export QROX_MTP_PAIR_TUNE=0,1,0,1,1,0 QROX_PROFILE_MTP_EXPERTS=1
    export QROX_MTP_LIVE_RUN=1
elif [[ ${QROX_COMPARE_STACK_PAIR:-0} == 1 ]]; then
    [[ ${QROX_COMPARE_HEAD_LANES:-0} == 0 && ${QROX_COMPARE_PAIR_PRICE:-0} == 0 ]] || exit 2
    b=$a
    export QROX_MTP_STACK_PAIR=0,1,1,0 QROX_PROFILE_MTP_EXPERTS=1
    export QROX_MTP_FLAT_TWO=0 QROX_MTP_QUEUE_LOCAL=0 QROX_MTP_SPLIT_TAIL=0
    export QROX_MTP_DIRECT_GROUP=0 QROX_MTP_Q6_TWO=off QROX_MTP_STAGE_DOWN=0
elif [[ ${QROX_COMPARE_HEAD_LANES:-0} == 1 ]]; then
    [[ ${QROX_COMPARE_PAIR_PRICE:-0} == 0 ]] || exit 2
    b=$a
    export QROX_HEAD16=1 QROX_HEAD_LANES=1 QROX_HEAD_PANEL6=0 QROX_DRAFT_HEAD2=1
    export QROX_HEAD_LANES_PAIR=0,1,1,0
elif [[ ${QROX_COMPARE_PAIR_PRICE:-0} == 1 ]]; then
    [[ ${QROX_COMPARE_CALIBRATE:-0} == 0 ]] || exit 2
    a=${4:-50,95,80}
    b=$a
    case ${QROX_POLICY_ORDER:-ABBA} in
        ABBA) export QROX_MTP_PAIR_PRICE=0,1,1,0 ;;
        BAAB) export QROX_MTP_PAIR_PRICE=1,0,0,1 ;;
        *) exit 2 ;;
    esac
elif [[ ${QROX_COMPARE_CALIBRATE:-0} == 1 ]]; then
    b=$a
    case ${QROX_POLICY_ORDER:-ABBA} in
        ABBA) export QROX_MTP_CALIBRATE=0,1,1,0 ;;
        BAAB) export QROX_MTP_CALIBRATE=1,0,0,1 ;;
        *) exit 2 ;;
    esac
elif [[ ${QROX_COMPARE_LOW_WINDOW:-0} == 1 ]]; then
    [[ ${QROX_COMPARE_SINGLE_WINDOW:-0} == 0 && ${QROX_COMPARE_FIRST_WINDOW:-0} == 0 && ${QROX_COMPARE_CLUSTER:-0} == 0 && ${QROX_COMPARE_WEAK_WINDOW:-0} == 0 ]] || exit 2
    b=$a
    case ${QROX_POLICY_ORDER:-ABBA} in
        ABBA) export QROX_MTP_LOW_WINDOW=0,1,1,0; expected=false,true,true,false ;;
        BAAB) export QROX_MTP_LOW_WINDOW=1,0,0,1; expected=true,false,false,true ;;
        *) exit 2 ;;
    esac
elif [[ ${QROX_COMPARE_SINGLE_WINDOW:-0} == 1 ]]; then
    [[ ${QROX_COMPARE_FIRST_WINDOW:-0} == 0 && ${QROX_COMPARE_CLUSTER:-0} == 0 && ${QROX_COMPARE_WEAK_WINDOW:-0} == 0 ]] || exit 2
    b=$a
    case ${QROX_POLICY_ORDER:-ABBA} in
        ABBA) export QROX_MTP_SINGLE_WINDOW=0,1,1,0; expected=false,true,true,false ;;
        BAAB) export QROX_MTP_SINGLE_WINDOW=1,0,0,1; expected=true,false,false,true ;;
        *) echo "expected QROX_POLICY_ORDER=ABBA or BAAB" >&2; exit 2 ;;
    esac
elif [[ ${QROX_COMPARE_WEAK_WINDOW:-0} == 1 ]]; then
    [[ ${QROX_COMPARE_FIRST_WINDOW:-0} == 0 && ${QROX_COMPARE_CLUSTER:-0} == 0 ]] || exit 2
    b=$a
    export QROX_MTP_WEAK_WINDOW=0,1,1,0
elif [[ ${QROX_COMPARE_CLUSTER:-0} == 1 ]]; then
    [[ ${QROX_COMPARE_FIRST_WINDOW:-0} == 0 ]] || exit 2
    b=$a
    export QROX_MTP_CLUSTER=0,1,1,0
elif [[ ${QROX_COMPARE_FIRST_WINDOW:-0} == 1 ]]; then
    b=$a
    export QROX_MTP_FIRST_WINDOW=0,1,1,0
fi
for policy in "$a" "$b"; do
    [[ $policy =~ ^(0|[1-9][0-9]?|100),([1-9][0-9]?|100),(0|[1-9][0-9]?|100)$ ]] || exit 2
    (( BASH_REMATCH[3] <= BASH_REMATCH[2] )) || exit 2
done
IFS=, read -r af ae ak <<<"$a"
IFS=, read -r bf be bk <<<"$b"
if [[ ${QROX_COMPARE_PAIR_PRICE:-0} == 1 ]]; then
    (( af > 0 && af < ae )) || { echo "pair pricing needs 0 < first < extend" >&2; exit 2; }
fi
t=${QROX_THREADS:-32}
[[ $t =~ ^[1-9][0-9]*$ ]] || exit 2
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
export QROX_THREADS="$t,$t,$t,$t" QROX_QSA_FLASH_INPUTS=1 QROX_MMAP_Q8=1
export QROX_MTP="$model" QROX_MTP_COARSE=2 QROX_MTP_COARSE_ROWS=${QROX_MTP_COARSE_ROWS:-32768}
export QROX_MTP_DRAFT=${QROX_POLICY_CAP:-5} QROX_MTP_FIRST_PCT="$af,$bf,$bf,$af"
export QROX_MTP_PREFIX_PCT="$ae,$be,$be,$ae" QROX_MTP_KEEP_PCT="$ak,$bk,$bk,$ak"
rounds=("$a" "$b" "$b" "$a")
if [[ ${QROX_COMPARE_PAIR_TUNE:-0} == 1 || -n ${QROX_COMPARE_CAP:-} ]]; then
    # Warm both paths before the measured ABBA sequence.
    export QROX_THREADS="$t,$t,$t,$t,$t,$t"
    rounds=("$a" "$b" "${rounds[@]}")
fi
if [[ -n ${QROX_COMPARE_CAP:-} ]]; then
    x=$QROX_MTP_DRAFT
    y=$QROX_COMPARE_CAP
    if [[ $y == run || $y == probe ]]; then y=$x; fi
    export QROX_MTP_DRAFT="$x,$y,$x,$y,$y,$x"
fi
export QROX_MTP_END=1
if [[ ${QROX_COMPARE_PAIR_TUNE:-0} != 1 ]]; then
    export QROX_MTP_SPLIT=1 QROX_MTP_GROUP_SPLIT=4
fi
export QROX_MTP_REJECT_HEAD=0 QROX_MTP_SHADOW=0 QROX_DRAFT_TRACE=1
"${CARGO_TARGET_DIR:-target}/release/qrox" "$model" --generate "$prompt" >"$work/run"
if [[ ${QROX_COMPARE_PAIR_TUNE:-0} == 1 ]]; then
    awk '
        /^seq=0 ids=/ { n++ }
        /^mtp_pair_tune / {
            if (n != 2 && n != 4 && n != 5) bad=1
            if ($4 ~ /^calls=[0-9]+$/ && substr($4,7)+0 > 16 && $NF ~ /^choice=(whole|split)$/) used[n]++
        }
        END { exit bad || n != 6 || !used[2] || !used[4] || !used[5] }
    ' "$work/run" || { echo "missing calibrated pair calls or wrong round order" >&2; exit 1; }
    grep -E '^(mtp_pair_tune |mtp_expert_width=2 )' "$work/run"
fi
if [[ ${QROX_COMPARE_STACK_PAIR:-0} == 1 ]]; then
    awk '
        /^seq=0 ids=/ { if (++n != settings+1) bad=1 }
        /^mtp_pair_projection=q6_down / {
            if (++samples != n || $3 !~ /^paired_bytes=[1-9][0-9]*$/) bad=1
        }
        /^mtp_stack_pair=/ {
            if (++settings != n || samples != n ||
                $0 != "mtp_stack_pair=" ((n==2 || n==3) ? "true" : "false")) bad=1
        }
        END { exit bad || n != 4 || samples != 4 || settings != 4 }
    ' "$work/run" || { echo "missing shared experts or wrong stack order" >&2; exit 1; }
    grep -E '^(mtp_stack_pair=|mtp_expert_width=2 |mtp_pair_projection=)' "$work/run"
fi
if [[ ${QROX_COMPARE_HEAD_LANES:-0} == 1 ]]; then
    awk '
        /^head_lanes_pair=/ {
            if (++settings != n+1 || $0 != "head_lanes_pair=" ((n==1 || n==2) ? "true" : "false")) bad=1
        }
        /^trimmed_head_width=2 / {
            if (++samples != n+1 || $2 !~ /^calls=[1-9][0-9]*$/) bad=1
        }
        /^seq=0 ids=/ { if (++n != settings || n != samples) bad=1 }
        END { exit bad || n != 4 || samples != 4 || settings != 4 }
    ' "$work/run" || { echo "missing pair samples or wrong lane layout order" >&2; exit 1; }
    grep -E '^(head_lanes_pair=|trimmed_head_width=2 )' "$work/run"
fi
if [[ ${QROX_COMPARE_PAIR_PRICE:-0} == 1 ]]; then
    awk -v pattern="$QROX_MTP_PAIR_PRICE" '
        BEGIN { split(pattern, enabled, ",") }
        /^mtp_pair_price=true$/ { ++active }
        /^seq=0 ids=/ { if (active != enabled[++n]) bad=1; active=0 }
        END { if (bad || n!=4 || active) exit 1 }
    ' "$work/run"
fi
if [[ ${QROX_COMPARE_CALIBRATE:-0} == 1 ]]; then
    awk -v pattern="$QROX_MTP_CALIBRATE" '
        BEGIN { split(pattern, enabled, ",") }
        /^mtp_calibrate=true$/ { ++active }
        /^seq=0 ids=/ { if (active != enabled[++n]) bad=1; active=0 }
        END { if (bad || n!=4 || active) exit 1 }
    ' "$work/run"
fi
if [[ ${QROX_COMPARE_LOW_WINDOW:-0} == 1 ]]; then
    [[ $(awk -F= '/^mtp_low_window=/{print $2}' "$work/run" | paste -sd, -) == "$expected" ]] || {
        echo "unexpected low-window order" >&2
        exit 1
    }
fi
if [[ ${QROX_COMPARE_SINGLE_WINDOW:-0} == 1 ]]; then
    [[ $(awk -F= '/^mtp_single_window=/{print $2}' "$work/run" | paste -sd, -) == "$expected" ]] || {
        echo "unexpected single-window order" >&2
        exit 1
    }
fi
if [[ ${QROX_COMPARE_WEAK_WINDOW:-0} == 1 ]]; then
    [[ $(awk -F= '/^mtp_weak_window=/{print $2}' "$work/run" | paste -sd, -) == false,true,true,false ]] || {
        echo "unexpected weak-window order" >&2
        exit 1
    }
fi
if [[ ${QROX_COMPARE_FIRST_WINDOW:-0} == 1 ]]; then
    [[ $(awk -F= '/^mtp_first_window=/{print $2}' "$work/run" | paste -sd, -) == false,true,true,false ]] || {
        echo "unexpected first-window order" >&2
        exit 1
    }
fi
if [[ ${QROX_COMPARE_CLUSTER:-0} == 1 ]]; then
    [[ $(awk -F= '/^mtp_cluster=/{print $2}' "$work/run" | paste -sd, -) == false,true,true,false ]] || {
        echo "unexpected cluster order" >&2
        exit 1
    }
fi
if [[ -n ${QROX_COMPARE_CAP:-} ]]; then
    if [[ $QROX_COMPARE_CAP == run || $QROX_COMPARE_CAP == probe ]]; then
        if [[ $QROX_COMPARE_CAP == probe ]]; then
            awk '/^mtp_probe_pct=98$/ { active=1 }
                 /^seq=0 ids=/ { ++n; if (active+0 != (n==2 || n==4 || n==5)) bad=1; active=0 }
                 END { exit bad || n!=6 }' "$work/run"
        fi
        awk '/^mtp_run_cap=true$/ { active=1 }
             /^seq=0 ids=/ { ++n; if (active+0 != (n==2 || n==4 || n==5)) bad=1; active=0 }
             END { exit bad || n!=6 }' "$work/run"
    fi
    [[ $(awk -F= '/^mtp_draft=/{print $2}' "$work/run" | paste -sd, -) == "$QROX_MTP_DRAFT" ]] || exit 1
fi
awk -f benches/check_mtp_match.awk "$work/run"
i=0
for policy in "${rounds[@]}"; do
    i=$((i+1))
    awk -v i="$i" '/^seq=0 ids=/ && ++n==i' "$work/run" >"$work/ids"
    bash benches/check_greedy.sh "$work/ids"
    actual=$(awk -F= '/^mtp_prefix_pct=/{e=$2} /^mtp_keep_pct=/{k=$2} /^mtp_first_pct=/{print $2 "," e "," k}' "$work/run" | sed -n "${i}p")
    [[ $actual == "$policy" ]] || { echo "round $i policy mismatch" >&2; exit 1; }
done
if [[ ${QROX_COMPARE_WEAK_WINDOW:-0} == 1 || ${QROX_COMPARE_LOW_WINDOW:-0} == 1 ]]; then
    awk -f benches/mtp_first_stats.awk "$work/run"
fi
grep -E '^(mtp_(draft|probe_pct|run_cap|pair_price|match|outcome|calibrate|low_window|single_window|single_pairs|weak_window|cluster|head_rows|prefix_pct|keep_pct|first_pct|first_window|first_bypassed|calls|committed|depth|bypass_proposal_ms)=|threads=|usage=decode )' "$work/run"
