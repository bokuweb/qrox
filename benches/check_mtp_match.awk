# Each depth must be the sum of its per-hit buckets, including the final
# verification without rollback. Allow rounding of ms to 2 and 3 decimals.
BEGIN {
    n=split("calls committed proposal_ms target_ms logits_ms recovery_ms", names, " ")
    for (i=1; i<=n; ++i) metric[names[i]]=1
}
/^mtp_match=/ || /^mtp_depth=/ {
    for (k in field) delete field[k]
    for (i=1; i<=NF; ++i) {
        split($i, pair, "=")
        field[pair[1]]=pair[2]+0
    }
    for (k in metric) if (!(k in field)) bad=1
}
/^mtp_match=/ {
    d=field["mtp_match"]
    h=field["hits"]
    if (!("hits" in field) || d<1 || d>5 || h<0 || h>d || seen[d,h]++ || field["calls"]<1) bad=1
    pending[d]=1
    accepted[d]+=h*field["calls"]
    for (k in metric) sum[d,k]+=field[k]
}
/^mtp_depth=/ {
    d=field["mtp_depth"]
    if (!pending[d] || accepted[d]!=field["accepted"] || d*field["calls"]!=field["proposed"]) bad=1
    for (k in metric) {
        delta=sum[d,k]-field[k]
        if (delta>0.01 || delta< -0.01) bad=1
        delete sum[d,k]
    }
    delete pending[d]
    delete accepted[d]
    for (h=0; h<=5; ++h) delete seen[d,h]
}
/^threads=/ {for (d in pending) bad=1}
END {
    for (d in pending) bad=1
    if (bad) {
        print "MTP depth and match counters disagree" > "/dev/stderr"
        exit 1
    }
}
