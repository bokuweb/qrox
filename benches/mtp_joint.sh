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
order=(A A B C C B A C A B B A C)
export QROX_THREADS='' QROX_MTP_COARSE_ROWS='' QROX_MTP_CLUSTER='' QROX_MTP_JOINT_SCAN=''
for mode in "${order[@]}"; do
    case "$mode" in
        A) rows=32768 cluster=1 joint=0 ;;
        B) rows=32768 cluster=1 joint=1 ;;
        C) rows=248320 cluster=0 joint=0 ;;
    esac
    sep=${QROX_THREADS:+,}
    QROX_THREADS+=$sep$threads
    QROX_MTP_COARSE_ROWS+=$sep$rows
    QROX_MTP_CLUSTER+=$sep$cluster
    QROX_MTP_JOINT_SCAN+=$sep$joint
done
"${CARGO_TARGET_DIR:-target}/release/qrox" "$model" --generate "$prompt" >"$work/run"
bash benches/check_greedy.sh "$work/run"
awk -v order="${order[*]}" '
BEGIN { n=split(order, modes, " "); FS="[ =]+" }
/^mtp_joint_scan=/ { joint=$2 }
/^mtp_cluster=/ { cluster=$2 }
/^mtp_coarse_prefix_rows=/ { prefix=$2 }
/^usage=decode / { faults=$6 }
/^mtp_head_rows=/ { rows=$2; head=$4 }
/^mtp_calls=/ { calls=$2; acceptance=$0; sub(/ mtp_context_ms=.*/, "", acceptance) }
/^threads=/ { for (j=1;j<NF;j++) if ($j=="per_seq_tps") tps=$(j+1) }
/^seq=0 ids=/ {
    mode=modes[++i]
    if (i==1) { ref=$0; base=acceptance; base_rows=rows }
    if ($0!=ref || (mode!="C" && (base!=acceptance || base_rows!=rows))) exit 1
    if (joint!=(mode=="B"?"true":"false") || cluster!=(mode=="C"?"false":"true")) exit 1
    if (prefix!=(mode=="C"?248320:32768) || head<=0 || tps<=0 || calls<=0 || faults=="") exit 1
    if (i>1) print mode, "rows=" rows, "head_ms=" head, "calls=" calls, "major=" faults, "tok/s=" tps
    joint=cluster=prefix=rows=head=calls=faults=tps=acceptance=""
}
END { if (i!=n) exit 1 }
' "$work/run"
