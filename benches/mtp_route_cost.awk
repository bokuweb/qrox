# One single-request QROX_PROFILE_MTP_EXPERTS=1 run per file.
# Replace entire low-confidence rounds by kept scalar steps. This fixes
# the later starting positions and never imputes unobserved acceptances.
function field(i, name, a) {
    if (split($i,a,"=")!=2 || a[1]!=name || a[2]!~/^[0-9]+$/) bad=1
    return a[2]+0
}
/^mtp_routes=/ {
    width=field(1,"mtp_routes")
    score=field(2,"first_pct")
    kept=field(3,"kept")
    row=field(4,"row_bytes")
    bytes=field(5,"unique_bytes")
    waste=field(6,"discarded_bytes")
    if (reports || width<2 || width>6 || score>100 || kept<1 || kept>width ||
        row<=0 || bytes<row || bytes>width*row || waste>bytes-row || bytes-waste>kept*row || waste>(width-kept)*row) bad=1
    calls++
    serial+=kept*row
    grouped+=bytes
    suffix+=bytes-row
    discarded+=waste
    for (p=0;p<=100;p+=10) {
        skip=(score<p)
        replaced[p]+=skip
        lost[p]+=skip*(kept-1)
        cost[p]+=skip ? kept*row : bytes
    }
}
/^mtp_expert_traffic_calls=/ {
    reports++
    if (field(1,"mtp_expert_traffic_calls")!=calls ||
        field(2,"unique_bytes")!=grouped || field(3,"suffix_bytes")!=suffix ||
        field(4,"discarded_bytes")!=discarded) bad=1
}
END {
    if (!calls || reports!=1 || bad) {
        print "expected one complete scored MTP traffic profile" > "/dev/stderr"
        exit 1
    }
    printf "calls=%d serial_bytes=%.0f grouped_bytes=%.0f discarded_bytes=%.0f\n",calls,serial,grouped,discarded
    for (p=0;p<=100;p+=10)
        printf "floor=%d replaced=%d extra_steps=%d bytes=%.0f vs_serial=%.5f\n",p,replaced[p],lost[p],cost[p],cost[p]/serial
}
