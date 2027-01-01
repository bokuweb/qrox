# Two warmups then ABBA. Compare only identical single-sequence verifier work.
BEGIN { if (split(ENVIRON["QROX_THREADS"], expected, ",") != 6) exit 1 }
function value(key,    i,a) {
    for (i=1;i<=NF;i++) {
        split($i,a,"=")
        if (a[1]==key && a[2] ~ /^[0-9]+([.][0-9]+)?$/) return a[2]+0
    }
    bad=1
}
/^mtp_chain_gate=true$/ { gates++ }
/^usage=decode / {
    usage++
    faults=value("major")
    cores=value("cores")
    rss=value("process_peak_mib")
}
/^mtp_routes=/ { path=path "|" $0 }
/^mtp_first_score=/ { path=path "|" $1 " " $2 " " $3 " " $4 }
/^mtp_calls=/ {
    drafts++
    draft=value("mtp_draft_ms")
    work=$0
    sub(/ mtp_context_ms=.*/, "",work)
}
/^mtp_expert_traffic_calls=/ { traffic++; work=work "|" $0 }
/^mtp_committed=/ {
    commits++
    work=work "|" $1 "|" $2
    target=value("mtp_target_ms")
    logits=value("mtp_logits_ms")
    recovery=value("mtp_recovery_ms")
}
/^threads=/ {
    times++
    workers=value("threads")
    if (workers!=expected[n+1] || value("batch")!=1 || value("predicted")!=ENVIRON["QROX_PREDICT"]) bad=1
    first=value("first_ms")
    ms=value("decode_ms")
    rate=value("per_seq_tps")
}
/^seq=0 ids=/ {
    n++
    if (path=="") bad=1
    work=work path
    path=""
    if (n==1) { ref=$0; base=work }
    if ($0!=ref || base!=work || gates!=1 || usage!=1 || drafts!=1 || traffic!=1 ||
        commits!=1 || times!=1 || ms<=0 || rate<=0) bad=1
    if (n>2) {
        printf "threads=%d first_ms=%.2f decode_ms=%.2f tok_s=%.3f draft_ms=%.2f target_ms=%.2f logits_ms=%.2f recovery_ms=%.2f cores=%.2f major=%d process_peak_mib=%.1f\n",workers,first,ms,rate,draft,target,logits,recovery,cores,faults,rss
        total[workers]+=ms
        major+=faults
    }
    gates=usage=drafts=traffic=commits=times=0
}
END {
    if (bad || path!="" || n!=6 || gates+usage+drafts+traffic+commits+times ||
        expected[1]==expected[2] || expected[1]!=expected[3] || expected[1]!=expected[6] ||
        expected[2]!=expected[4] || expected[2]!=expected[5]) {
        print "inconsistent worker counts, MTP work, timing records or IDs" > "/dev/stderr"
        exit 1
    }
    ratio=major ? "unavailable" : sprintf("%.4f",total[expected[1]]/total[expected[2]])
    printf "base_threads=%d test_threads=%d decode_speedup=%s major=%d\n",expected[1],expected[2],ratio,major
}
