# Compare Q5_K projection policies on identical verifier routes. The byte
# estimate describes pair-wise traversal even when sharing is enabled.
function number(key,   i,f) {
    for (i=1;i<=NF;i++)
        if (split($i,f,"=")==2 && f[1]==key && f[2]~/^[0-9]+([.][0-9]+)?$/) return f[2]+0
    bad=1
    return -1
}
BEGIN { split(ENVIRON["QROX_SHARE_Q45"], modes, ",") }
/^share_q45=/ {
    if (++n!=done+1 || $1!="share_q45=" (modes[n] ? "true" : "false")) bad=1
    route=""
    bytes=last=width=calls=unique=0
    total=-1
    faults=rate=-1
}
/^mtp_first_pct=/ { if (++floors!=n || $0!="mtp_first_pct=40") bad=1 }
/^usage=decode / { faults=number("major") }
/^threads=/ { rate=number("per_seq_tps") }
/^mtp_expert_traffic_calls=/ { total=number("unique_bytes") }
/^mtp_expert_width=/ {
    if (width) bad=1
    width=number("mtp_expert_width")
    if (width<=last || width<2 || width>6) bad=1
    calls+=number("calls")
    unique+=number("unique_bytes")
    limit=number("separate_bytes")-number("unique_bytes")
    signature=$1 " " $2 " " $3 " " $4
}
/^mtp_q5_width=/ {
    if (!width || width!=number("mtp_q5_width")) bad=1
    extra=number("pair_extra_bytes")
    if (extra>limit || (width==2 && extra)) bad=1
    route=route "|" signature " " $0
    bytes+=extra
    last=width
    width=0
}
/^mtp_expert_split=true / {
    if (++done!=n || width || !last || faults<0 || rate<=0) bad=1
    if (calls!=number("calls") || unique!=total) bad=1
    if (n==1) expected=route
    if (expected!=route) bad=1
    printf "q5_round=%d shared=%d pair_extra_bytes=%.0f dispatch_ms=%.2f tps=%.3f major=%d\n", n,modes[n],bytes,number("dispatch_ms"),rate,faults
}
END {
    if (bad || done!=6 || n!=6 || floors!=6) {
        print "inconsistent Q5_K profile, settings or width totals" > "/dev/stderr"
        exit 1
    }
}
