# Join the live route prefix with the timing of its verification. draft_keep
# reports the allocated width, which includes padding on short MTP chains.
function get(key,   i,f) {
    for (i=1;i<=NF;i++)
        if (split($i,f,"=")==2 && f[1]==key && f[2]~/^[0-9]+([.][0-9]+)?$/) return f[2]+0
    bad=1
    return -1
}
/^mtp_routes=/ {
    if (pending) bad=1
    pending=1
    live=get("mtp_routes")
    kept=get("kept")
    if (live<2 || live>6 || kept<1 || kept>live) bad=1
    kind=kept==1 ? "first" : (kept<live ? "later" : "full")
    waste[kind]+=get("discarded_bytes")
    next
}
/^draft_keep=/ {
    if (!pending || get("draft_keep")!=kept || get("width")<live) bad=1
    pending=0
    count[kind]++
    commits[kind]+=kept
    draft[kind]+=get("proposal_ms")
    target[kind]+=get("target_ms")
    head[kind]+=get("logits_ms")
    recovery[kind]+=get("recovery_ms")
    total[kind]+=get("batch_ms")
    next
}
/^mtp_expert_traffic_calls=/ {
    if (pending || get("mtp_expert_traffic_calls")!=count["first"]+count["later"]+count["full"] ||
        get("discarded_bytes")!=waste["first"]+waste["later"]+waste["full"]) bad=1
    if (bad) exit 1
    round++
    split("first later full",labels," ")
    for (i=1;i<=3;i++) {
        k=labels[i]
        if (count[k])
            printf "round=%d outcome=%s calls=%d committed=%d proposal_ms=%.3f target_ms=%.3f logits_ms=%.3f recovery_ms=%.3f batch_ms=%.3f discarded_bytes=%.0f\n", round,k,count[k],commits[k],draft[k],target[k],head[k],recovery[k],total[k],waste[k]
        count[k]=commits[k]=draft[k]=target[k]=head[k]=recovery[k]=total[k]=waste[k]=0
    }
}
END {
    if (!round || bad || pending || count["first"]+count["later"]+count["full"]) {
        print "incomplete or inconsistent MTP route and timing records" > "/dev/stderr"
        exit 1
    }
}
