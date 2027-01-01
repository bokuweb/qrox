# The worker summary follows the IDs. Finish each round at mtp_expert_split.
BEGIN { n=split(order, modes, " "); FS="[ =]+" }
/^mtp_live_run=/ { live=$2 }
/^mtp_draft_run=/ { run=$2 }
/^mtp_joint_scan=/ { joint=$2 }
/^tile_sum=/ { tile=$2 }
/^share_q45=/ { reuse=$4 }
/^usage=decode / { faults=$6 }
/^threads=/ { for (j=1;j<NF;j++) if ($j=="per_seq_tps") tps=$(j+1) }
/^mtp_expert_traffic_calls=/ { calls=$2; bytes=$4 }
/^mtp_committed=/ { target=$6 }
/^seq=0 ids=/ {
    if (!i) ref=$0
    if ($0!=ref || ++seen!=1) exit 1
}
/^mtp_expert_width=/ {
    if (width || $2<2 || $2>6) exit 1
    width=$2
    layers+=$4
    unique+=$6
    separate+=$8
    dispatch+=$10
}
/^mtp_expert_phases=/ {
    if ($2!=width || $3!="setup_ms" || $5!="reduce_ms") exit 1
    setup+=$4
    reduce+=$6
    width=0
}
/^mtp_expert_split=/ {
    mode=modes[++i]
    if (seen!=1 || live!="true" || run!="true" || joint!="true") exit 1
    if (reuse!=(mode=="A"?"false":"true") || tile!=(mode=="C"?"true":"false")) exit 1
    if (width || calls<=0 || layers!=40*calls || layers!=$4 || unique!=bytes || separate<unique) exit 1
    if (setup<=0 || reduce<=0 || dispatch<=0 || tps<=0 || target<=0 || faults=="") exit 1
    if (i==1) { base=unique; all=separate }
    if (unique!=base || separate!=all) exit 1
    if (i>1) print mode, "setup_ms=" setup, "dispatch_ms=" dispatch, "reduce_ms=" reduce, "target_ms=" target, "major=" faults, "tok/s=" tps
    run=joint=tile=reuse=tps=target=faults=calls=bytes=""
    seen=layers=unique=separate=dispatch=setup=reduce=0
}
END { if (i!=n || seen || width) exit 1 }
