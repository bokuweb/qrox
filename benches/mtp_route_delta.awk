# Compare the last decoded position of sequential cumulative and isolated
# replays. Emit counts only, never the potentially sensitive expert IDs.
# awk -f benches/mtp_route_delta.awk cumulative.trace isolated.trace
function fail() { bad=1; exit 1 }
FNR==1 { run++ }
/^scalar_route / {
    if (NF!=9) fail()
    for (i=2;i<=9;i++) {
        id=$i
        if (i==2 && !sub(/^ids=\[/,"",id)) fail()
        if (i==9 ? !sub(/\]$/,"",id) : !sub(/,$/,"",id)) fail()
        if (id !~ /^[0-9]+$/ || id+0>=256) fail()
        for(j=2;j<i;j++) if (ids[j]==id) fail()
        ids[i]=id
    }
    ready=FNR+1
}
/^layer=/ {
    l=layers[run]++
    if (ready!=FNR || $1!="layer=" l || $2 !~ /^rel_l2=[0-9]+[.][0-9]+$/) fail()
    ready=0
    err[run,l]=substr($2,8)+0
    for (i=2;i<=9;i++) {
        if (run==1) chosen[l,ids[i]]=1
        else if (!((l,ids[i]) in chosen)) diff[l]++
    }
}
END {
    if (bad || run!=2 || layers[1]!=40 || layers[2]!=40) {
        print "expected two sequential traces with a scalar route for each final layer" > "/dev/stderr"
        exit 1
    }
    for (l=0;l<40;l++) {
        total+=diff[l]
        delta=err[1,l]-err[1,l-1]
        if (delta>peak) {peak=delta; where=l}
        if (diff[l]) printf "layer=%d replacements=%d cumulative=%.8f isolated=%.8f delta=%+.8f\n",l,diff[l],err[1,l],err[2,l],delta
    }
    printf "replacements=%d/320 max_increase=%.8f layer=%d\n",total,peak,where
}
