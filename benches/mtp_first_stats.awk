# Input is QROX_DRAFT_TRACE output. No token IDs are emitted.
# Classify by the printed score (six decimal places) for diagnostics only.
BEGIN { FS="[ =]" }
/^mtp_first_score=/ {
    if (NF != 10 || $3 != "bypass" || $5 != "hit" || $7 != "committed" ||
        $9 != "elapsed_ms" || $2 < 0 || $2 > 1 || $4 !~ /^[01]$/ ||
        $6 !~ /^[01]$/ || $8 < 1 || $10 < 0) bad=1
    i=2*($2>=0.5)+$4
    calls[i]++
    hits[i]+=$6
    tokens[i]+=$8
    ms[i]+=$10
    n++
}
/^mtp_first_bypassed=/ {
    if ($2 != calls[1]+calls[3]) bad=1
    reports++
}
/^mtp_calls=/ {
    if ($2 != n || n == 0 || reports != ++rounds) bad=1
    for (i=0;i<4;i++) {
        if (calls[i]) printf "first_round=%d score=%s bypass=%d calls=%d hits=%d committed=%d elapsed_ms=%.3f\n", rounds, (i<2?"low":"high"), i%2, calls[i], hits[i], tokens[i], ms[i]
        calls[i]=hits[i]=tokens[i]=ms[i]=0
    }
    n=0
}
END { if (bad || !rounds || n || reports!=rounds) exit 1 }
