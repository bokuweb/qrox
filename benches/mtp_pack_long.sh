#!/usr/bin/env bash
# Measure 4/5-row GDN verification separately from 2/3-row input packing.
set -euo pipefail
model=${1:?first GGUF shard with MTP}
prompt=${2:?prompt IDs}
export QROX_EXPECT_IDS=${3:?standard greedy IDs}
export QROX_PREDICT=$(awk '{n+=NF} END {print n+0}' "$QROX_EXPECT_IDS")
t=${QROX_THREADS:-32}
[[ $t =~ ^[1-9][0-9]*$ && $QROX_PREDICT -gt 5 ]]
umask 077
log=$(mktemp)
trap 'rm -f "$log"' EXIT
export QROX_THREADS=$t,$t,$t,$t,$t,$t,$t,$t,$t,$t
export QROX_PACK_LONG=1,0,0,1,1,0,1,0,0,1 QROX_PACK_PREFIX=0
export QROX_MMAP_Q8=1 QROX_MTP="$model" QROX_MTP_COARSE=2 QROX_MTP_COARSE_ROWS=32768
export QROX_MTP_DRAFT=${QROX_MTP_DRAFT:-4} QROX_MTP_FIRST_PCT=40 QROX_MTP_END=1
[[ $QROX_MTP_DRAFT =~ ^[345]$ ]]
export QROX_MTP_PREFIX_PCT=75 QROX_MTP_KEEP_PCT=55 QROX_MTP_DEEP_KEEP_PCT=75
export QROX_MTP_SPLIT=1 QROX_MTP_GROUP_SPLIT=4 QROX_MTP_LIVE_RUN=1
export QROX_MTP_CHAIN_GATE=1 QROX_MTP_CHAIN_PROBE=1 QROX_MTP_PROBE_PCT=90 QROX_MTP_PROBE_KEEP_PCT=85
"${QROX_BIN:-target/release/qrox}" "$model" --generate "$prompt" >"$log"
bash benches/check_greedy.sh "$log"
[[ $(grep -c " gdn_prefix=true" "$log") -eq 10 ]]
[[ $(grep -c '^seq=0 ids=' "$log") -eq 10 && $(grep '^seq=0 ids=' "$log" | sort -u | wc -l) -eq 1 ]]
awk -v flags="$QROX_PACK_LONG" '
BEGIN {split(flags,enabled,",")}
/^pack_long_4=/ {
    split($1,a,"="); split($2,b,"=")
    if (a[2]+b[2] == 0) exit 1
    calls++
    print
}
/^threads=/ {print "round=" ++n, "packed=" enabled[n], $0}
/^usage=decode / || /^mtp_committed=/ {print}
END {if (n!=10 || calls!=5) exit 1}
' "$log"
