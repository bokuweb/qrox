#!/usr/bin/env bash
# One warmup followed by three balanced rotations of scalar, MTP and gated MTP.
set -euo pipefail
model=${1:?first Q6 shard}
prompt=${2:?prompt IDs}
threads=${QROX_THREADS:-4}
[[ $threads =~ ^[1-9][0-9]*$ ]] || exit 2
umask 077
log=$(mktemp)
trap 'rm -f "$log"' EXIT
export QROX_THREADS="$threads,$threads,$threads,$threads,$threads,$threads,$threads,$threads,$threads,$threads"
export QROX_PREDICT=${QROX_PREDICT:-48} QROX_MMAP_Q8=1 QROX_MTP="$model"
export QROX_MTP_COARSE=2 QROX_MTP_COARSE_ROWS=${QROX_MTP_COARSE_ROWS:-32768} QROX_MTP_REJECT_HEAD=0
export QROX_MTP_SPLIT=1 QROX_MTP_GROUP_SPLIT=4 QROX_GDN_PREFIX=1
export QROX_LIVE_PLE=1 QROX_BORROW_PAIR=1 QROX_FUSE_GATE2=1 QROX_MTP_END=1
export QROX_DRAFT_TRACE=0 QROX_PROFILE_MTP_EXPERTS=0
export QROX_MTP_DRAFT=2,0,2,2,2,2,0,2,0,2
export QROX_MTP_PREFIX_PCT=95,0,95,95,95,95,0,95,0,95
export QROX_MTP_KEEP_PCT=80,0,80,80,80,80,0,80,0,80
export QROX_DRAFT_EARLY=0 QROX_MTP_SAVINGS=0
export QROX_MTP_PAIR_BANDS=0 QROX_MTP_COLD_PAUSE=0
case ${QROX_FLOOR_MODE:-confidence} in
    bands|cold)
        export QROX_DRAFT_RATE=0 QROX_MTP_LOSS_PAUSE=0 QROX_MTP_FIRST_PCT=0
        export QROX_MTP_PAIR_BANDS=0,0,0,1,0,1,0,1,0,0
        if [[ $QROX_FLOOR_MODE == cold ]]; then
            export QROX_MTP_COLD_PAUSE=$QROX_MTP_PAIR_BANDS
            export QROX_MTP_PAIR_BANDS=1,0,1,1,1,1,0,1,0,1
        fi ;;
    confidence)
        export QROX_DRAFT_RATE=0 QROX_MTP_LOSS_PAUSE=0
        export QROX_MTP_FIRST_PCT=0,0,0,60,0,60,0,60,0,0 ;;
    pause)
        [[ $QROX_PREDICT =~ ^[1-9][0-9]*$ && $QROX_PREDICT -ge 32 ]] || exit 2
        export QROX_MTP_FIRST_PCT=0 QROX_DRAFT_RATE=1
        export QROX_MTP_LOSS_PAUSE=0,0,0,1,0,1,0,1,0,0 ;;
    *) exit 2 ;;
esac
"${QROX_BIN:-target/release/qrox}" "$model" --generate "$prompt" >"$log"
if [[ ${QROX_FLOOR_MODE:-confidence} =~ ^(bands|cold)$ ]]; then
    awk -v cold="$QROX_FLOOR_MODE" '
    /^mtp_cold_pause=/ { pause = ($0 == "mtp_cold_pause=true"); settings++ }
    /^mtp_cold_pauses=/ { split($1,field,"="); pauses += field[2]; reports++ }
    /^mtp_draft=/ { draft = ($0 == "mtp_draft=2") }
    /^mtp_pair_bands=/ { enabled = ($0 == "mtp_pair_bands=true"); flags++ }
    /^threads=/ {
        mode = substr("BABCBCACAB", ++n, 1)
        bands = (mode == "C" || (cold == "cold" && mode == "B"))
        if (draft != (mode != "A") || enabled != bands || flags != n) exit 1
        if (pause != (cold == "cold" && mode == "C") || settings != n) exit 1
    }
    END {
        if (n != 10 || reports != (cold == "cold" ? 3 : 0)) exit 1
        if (cold == "cold" && !pauses) print "No cold streaks, overhead only"
    }' "$log" || { echo "unexpected bands benchmark configuration" >&2; exit 1; }
elif [[ ${QROX_FLOOR_MODE:-confidence} == pause ]]; then
    # Reject silent fallbacks and misplaced flags, even if the IDs match.
    awk '
    /^mtp_draft=/ { draft = ($0 == "mtp_draft=2") }
    /^draft_rate_pauses=/ { guard = 1 }
    /^mtp_loss_pause=true / { loss = 1 }
    /^threads=/ {
        mode = substr("BABCBCACAB", ++n, 1)
        if (draft != (mode != "A") || guard+0 != (mode != "A") || loss+0 != (mode == "C")) exit 1
        draft = guard = loss = 0
    }
    END { if (n != 10) exit 1 }' "$log" || { echo "unexpected pause benchmark configuration" >&2; exit 1; }
fi
awk '/^seq=0 ids=/{if (++n==1) ids=$0; if (ids!=$0) bad=1}
END {if (bad || n!=10) {print "incomplete run or output IDs diverged" > "/dev/stderr"; exit 1}}' "$log"
grep -E '^(mtp_cold_pause=|mtp_cold_pauses=|mtp_pair_bands=|mtp_loss_pause=|draft_rate_pauses=|threads=|usage=decode|mtp_draft=|mtp_first_pct=|mtp_first_bypassed=|mtp_calls=|mtp_bypass_proposal_ms=|mtp_committed=)' "$log"
