#!/usr/bin/env bash
# Greedy references around ABBA DFlash verification in one process.
set -euo pipefail
model=${1:?first target GGUF shard}
drafter=${2:?DFlash2 model.safetensors}
prompt=${3:?prompt token IDs}
threads=${QROX_THREADS:-32}
export QROX_PREDICT=${QROX_PREDICT:-112}
[[ $threads =~ ^[1-9][0-9]*$ && $QROX_PREDICT =~ ^[1-9][0-9]*$ ]] || exit 2
export QROX_THREADS=$threads,$threads,$threads,$threads,$threads,$threads
export QROX_DFLASH="$drafter" QROX_DFLASH_ENABLE=0,1,1,1,1,0
export QROX_DFLASH_REJECT_HEAD=0,0,1,1,0,0 QROX_DFLASH_BACKOFF=0
export QROX_DRAFT_TRACE=1 QROX_MTP_REJECT_HEAD=0 QROX_DRAFT_TRIM=0
cap=${QROX_COMPARE_DFLASH_CAP3:-0}
cap_width=3
case ${QROX_COMPARE_DFLASH_CAP2:-0} in
    0) ;;
    1) [[ $cap == 0 ]] || exit 2; cap=1; cap_width=2 ;;
    *) exit 2 ;;
esac
prefix=${QROX_COMPARE_DFLASH_PREFIX3:-0}
[[ $prefix == 0 || ($prefix == 1 && $cap == 1) ]] || exit 2
adaptive=${QROX_COMPARE_DFLASH_ADAPTIVE_WIDTH:-0}
export QROX_DFLASH_PREFIX3=0 QROX_DFLASH_ADAPTIVE_WIDTH=0
trim=${QROX_COMPARE_DFLASH_TRIM:-0}
pack=${QROX_COMPARE_DFLASH_PACK:-0}
first=${QROX_COMPARE_DFLASH_SKIP_FIRST:-0}
panel=${QROX_COMPARE_DFLASH_ATTENTION:-0}
five=${QROX_COMPARE_DFLASH_HEAD5:-0}
if [[ $five == 1 && $panel == 0 ]]; then panel=1
elif [[ $five != 0 ]]; then exit 2
fi
case "$trim:$pack:$first:$panel" in
    0:0:0:0|1:0:0:0|0:1:0:0|0:0:1:0|0:0:0:1) ;;
    *) exit 2 ;;
esac
conservative=${QROX_COMPARE_DFLASH_CONSERVATIVE:-0}
route_width=${QROX_COMPARE_DFLASH_ROUTE_WIDTH:-0}
score_prefix=${QROX_COMPARE_DFLASH_SCORE_PREFIX:-0}
export QROX_DFLASH_ROUTE_WIDTH=0 QROX_DFLASH_SCORE_PREFIX=0
case "$score_prefix" in
    0) ;;
    1)
        [[ "$route_width:$conservative" == 0:0 ]] || exit 2
        conservative=1
        export QROX_DFLASH_SCORE_PREFIX=0,0,1,1,0,0
        ;;
    *) exit 2 ;;
esac
case "$route_width:$conservative" in
    0:0|0:1) ;;
    1:0)
        # Use the same trim-vs-policy schedule and profile both arms.
        conservative=1
        export QROX_PROFILE_MTP_EXPERTS=1 QROX_DFLASH_MTP_EXPERTS=1
        export QROX_DFLASH_ROUTE_WIDTH=0,0,1,1,0,0
        ;;
    *) exit 2 ;;
esac
inputs=${QROX_COMPARE_DFLASH_INPUTS:-0}
probe=${QROX_COMPARE_DFLASH_PROBE:-0}
suffix=${QROX_COMPARE_DFLASH_SUFFIX:-0}
case "$suffix" in
    0) export QROX_DFLASH_SUFFIX=0 ;;
    1)
        [[ "$probe:$conservative:$inputs:$trim:$pack:$first:$panel:$cap:$adaptive" == 0:0:0:0:0:0:0:0:0 ]] || exit 2
        export QROX_DFLASH_SUFFIX=0,0,1,1,0,0 QROX_DRAFT_TRIM=0,1,1,1,1,0
        export QROX_DFLASH_PANEL=0 QROX_DRAFT_BRIDGE=0
        ;;
    *) exit 2 ;;
esac
case "$probe" in
    0) export QROX_DFLASH_PROBE_HEAD=0 ;;
    1)
        [[ "$conservative:$inputs:$trim:$pack:$first:$panel:$cap:$adaptive" == 0:0:0:0:0:0:0:0 ]] || exit 2
        export QROX_DFLASH_PROBE_HEAD=0,0,1,1,0,0 QROX_DRAFT_TRIM=0,1,1,1,1,0
        export QROX_DFLASH_PANEL=0 QROX_DRAFT_BRIDGE=0
        ;;
    *) exit 2 ;;
esac
case "$conservative" in
    0) export QROX_DFLASH_CONSERVATIVE=0 ;;
    1)
        [[ "$inputs:$trim:$pack:$first:$panel:$cap:$adaptive" == 0:0:0:0:0:0:0 ]] || exit 2
        export QROX_DFLASH_CONSERVATIVE=0,0,1,1,0,0 QROX_DRAFT_TRIM=0,1,1,1,1,0
        if [[ $route_width == 1 || $score_prefix == 1 ]]; then export QROX_DFLASH_CONSERVATIVE=0; fi
        export QROX_DFLASH_PANEL=0 QROX_DRAFT_BRIDGE=0
        ;;
    *) exit 2 ;;
esac
case "$inputs" in
    0) ;;
    1)
        [[ "$trim:$pack:$first:$panel:$cap:$adaptive" == 0:0:0:0:0:0 ]] || exit 2
        export QROX_DFLASH_TRIM_INPUTS=0,0,1,1,0,0 QROX_DRAFT_TRIM=0,1,1,1,1,0
        export QROX_PLE_PARALLEL=1 QROX_PLE_CACHE=0 QROX_LOOKUP_REUSE=1
        ;;
    *) exit 2 ;;
esac
case "$adaptive" in
    0) ;;
    1)
        [[ "$trim:$pack:$first:$panel:$cap" == 0:0:0:0:0 ]] || exit 2
        export QROX_DFLASH_ADAPTIVE_WIDTH=0,0,1,1,0,0 QROX_DRAFT_TRIM=0,1,1,1,1,0
        export QROX_DFLASH_PANEL=0 QROX_DRAFT_BRIDGE=0
        ;;
    *) exit 2 ;;
esac
export QROX_DFLASH_SKIP_FIRST=0 QROX_DFLASH_CAP2=0 QROX_DFLASH_CAP3=0
if [[ $cap == 1 && "$trim:$pack:$first:$panel" == 0:0:0:0 ]]; then
    export "QROX_DFLASH_CAP${cap_width}=0,0,1,1,0,0" QROX_DRAFT_TRIM=0,1,1,1,1,0
    if [[ $prefix == 1 ]]; then
        export "QROX_DFLASH_CAP${cap_width}=0,1,1,1,1,0"
        export QROX_DFLASH_PREFIX3=0,0,1,1,0,0 QROX_DFLASH_PANEL=0 QROX_DRAFT_BRIDGE=0
    fi
elif [[ $cap != 0 ]]; then exit 2
fi
if [[ $first == 1 ]]; then
    export QROX_DFLASH_SKIP_FIRST=0,0,1,1,0,0 QROX_DRAFT_TRIM=0,1,1,1,1,0
fi
if [[ $pack == 1 ]]; then
    export QROX_DFLASH_REJECT_HEAD=0,1,1,1,1,0 QROX_PACK_Q8=0,0,head,head,0,0
fi
if [[ $suffix == 1 || $probe == 1 || $conservative == 1 || $inputs == 1 || $adaptive == 1 || $trim == 1 || $first == 1 || $cap == 1 ]]; then
    export QROX_DFLASH_REJECT_HEAD=0,1,1,1,1,0
    if [[ $trim == 1 ]]; then export QROX_DRAFT_TRIM=0,0,1,1,0,0; fi
    export QROX_LIVE_GDN=1 QROX_LIVE_QSA=1 QROX_LIVE_MIX=1 QROX_LIVE_COLUMNS=1
    export QROX_LIVE_ROUTER=1 QROX_LIVE_PLE=1
fi
export QROX_TILED_HEAD=1 QROX_HEAD_PANEL6=0 QROX_HEAD_COARSE=0
export QROX_DRAFT_HEAD_COLUMNS=1 QROX_DRAFT_MARGIN=0 QROX_DRAFT_PAUSE=0 QROX_DRAFT_RATE=0
dir=$(mktemp -d)
trap 'rm -rf "$dir"' EXIT
if [[ $panel == 1 ]]; then
    # The weight layout is fixed at load. Warm each process with a greedy reference.
    export QROX_THREADS=$threads,$threads QROX_DFLASH_ENABLE=0,1 QROX_DFLASH_REJECT_HEAD=0,1
    if [[ $five == 1 ]]; then
        export QROX_HEAD_PANEL6=0,1 QROX_DFLASH_REJECT_HEAD=0,0
    fi
    for layout in 1 2 2 1; do
        if [[ $five == 1 ]]; then
            export QROX_DFLASH_HEAD5=$((layout - 1))
            layout=2
        fi
        QROX_DFLASH_PANEL=$layout "${QROX_BIN:-target/release/qrox}" "$model" --generate "$prompt" >"$dir/run"
        grep -qx 'dflash_mlp_panel=true' "$dir/run" || { echo "missing MLP panels" >&2; exit 1; }
        attention=false
        if [[ $layout == 2 ]]; then attention=true; fi
        grep -qx "dflash_attention_panel=$attention" "$dir/run" || { echo "wrong attention layout" >&2; exit 1; }
        if [[ $five == 1 ]]; then
            active=false
            if [[ $QROX_DFLASH_HEAD5 == 1 ]]; then active=true; fi
            grep -qx "dflash_head5=$active" "$dir/run" || { echo "wrong draft head" >&2; exit 1; }
            grep -q '^head16=true head_panel6=true ' "$dir/run" || { echo "missing head panels" >&2; exit 1; }
        fi
        cat "$dir/run" >>"$dir/log"
    done
else
    "${QROX_BIN:-target/release/qrox}" "$model" --generate "$prompt" >"$dir/log"
fi
bash "$(dirname "$0")/check_greedy.sh" "$dir/log"
# Do not emit prompts or generated IDs. Keep per-trial sums separate from
# wall time because a short final suffix may use ordinary decoding.
awk -v score_prefix="$score_prefix" -v route_width="$route_width" -v suffix="$suffix" -v probe="$probe" -v conservative="$conservative" -v inputs="$inputs" -v adaptive="$adaptive" -v prefix="$prefix" -v cap_width="$cap_width" -v cap="$cap" -v five="$five" -v panel="$panel" -v first="$first" -v pack="$pack" -v trim="$trim" -v count="$QROX_PREDICT" '
function fail(msg) {print msg > "/dev/stderr"; bad=1; exit 1}
function val(name,   i,p) {
    for (i=1;i<=NF;i++) {
        split($i,p,"=")
        if (p[1]==name && p[2] ~ /^[0-9]+([.][0-9]+)?$/) return p[2]+0
    }
    fail("missing field " name)
}
/^pack_q8=/ {head=($0=="pack_q8=Head")}
/^draft_skip / {bypass++; draft+=val("proposal_ms"); keeps=keeps ":skip"}
/^draft_margin_skips=/ {reports++; if (val("draft_margin_skips")!=bypass) fail("skip count mismatch")}
/^dflash_routes=/ {
    n=val("dflash_routes"); k=val("kept"); row=val("row_bytes")
    u=val("unique_bytes"); lost=val("discarded_bytes")
    if (n<2 || n>6 || k<1 || k>n || !row || u<row || u>row*n || lost>u-row || lost>row*(n-k))
        fail("invalid grouped expert bytes")
    routes++; route_kept+=k; route_positions+=n
    grouped+=u; separate+=row*n; serial_bytes+=row*k; discarded+=lost
}
/^dflash_expert_traffic_calls=/ {
    if (route_report++ || !routes || val("dflash_expert_traffic_calls")!=routes ||
        val("unique_bytes")!=grouped || val("discarded_bytes")!=discarded)
        fail("expert traffic mismatch")
}
/^draft_keep=/ {
    keeps=keeps ":" val("draft_keep")
    if (adaptive && (trial==2 || trial==3)) {
        if (poor>=2) expected_short++
        poor=val("draft_keep")>=3 ? 0 : poor+1
    }
    calls++
    committed+=val("draft_keep")
    draft+=val("proposal_ms")
    target+=val("target_ms")
    logits+=val("logits_ms")
    recovery+=val("recovery_ms")
}
/^dflash_used=/ {
    if (val("dflash_used")!=committed || (live && positions!=committed+val("wasted"))) fail("draft accounting mismatch")
    printf "trial=%d %s\n", trial, $0
}
/^dflash_reused=/ && suffix {
    if ((trial!=2 && trial!=3) || measured[trial]++) fail("unexpected suffix schedule")
    reused=val("dflash_reused")
    printf "trial=%d reused=%d\n",trial,reused
}
/^dflash_calls=/ {
    proposals=val("dflash_calls")
    if (prefix || adaptive) short_calls=val("prefix_calls")
    layers=val("layers_ms")
    context=val("ctx_ms")
    head_ms=val("head_ms")
}
/^dflash_skipped_inputs=/ && inputs {
    if ((trial!=3 && trial!=4) || seen_inputs[trial]++ || val("dflash_skipped_inputs")!=expected_inputs[trial] || !expected_inputs[trial])
        fail("unexpected skipped DFlash inputs")
    printf "trial=%d %s\n",trial-1,$0
}
/^mtp_expert_split=/ {printf "trial=%d %s\n", trial-1, $0}
/^dflash_probe_calls=/ && probe {
    probes=val("dflash_probe_calls")
    if (val("early_rejects")>probes) fail("too many early rejects")
    printf "trial=%d %s\n",trial,$0
}
/^reject_head_calls=/ {seen++; skipped=val("skipped_rows")}
/^dflash_score_limit=/ {
    if (!score_prefix || (trial!=2 && trial!=3) || val("dflash_score_limit")<2 || val("dflash_score_limit")>6) fail("unexpected shortlist limit")
    limits++
}
/^draft_live=/ {
    if (adaptive && poor>=2 && val("draft_live")>3) fail("adaptive width exceeds cap")
    if (cap && (prefix || trial==2 || trial==3) && val("draft_live")>cap_width) fail("DFlash width exceeds cap")
    live++
    positions+=val("draft_live")
}
/^trimmed_head_width=/ {scans+=val("calls")}
/^threads=/ {
    if (val("batch")!=1 || val("predicted")!=count) fail("unexpected generation size")
    tps=val("per_seq_tps")
}
/^seq=0 ids=/ {
    if (!trial) ref=$0
    if (ref!=$0 || !tps) fail("reference mismatch or missing speed")
    cut=panel ? (trial==3 || trial==5) : (trial==2 || trial==3)
    if (reports!=(first && cut)) fail("unexpected skip setting")
    variant=!prefix && (trim || first || cap || adaptive || conservative || suffix) && cut
    if (trial==1 || (!prefix && (trim || first || cap || adaptive || conservative || suffix) && trial==2)) baseline[variant]=keeps
    plain=panel ? trial%2==0 : (trial==0 || trial==5)
    if (routes || (route_width && calls) || (suffix && calls && ENVIRON["QROX_PROFILE_MTP_EXPERTS"]=="1" && ENVIRON["QROX_DFLASH_MTP_EXPERTS"]=="1")) {
        if (!route_report || routes!=calls || route_kept!=committed || route_positions!=positions)
            fail("incomplete expert profile")
        printf "trial=%d expert_batches=%d grouped=%.0f separate=%.0f serial=%.0f discarded=%.0f shared_pct=%.2f vs_serial=%.3f\n",trial,routes,grouped,separate,serial_bytes,discarded,100*(1-grouped/separate),grouped/serial_bytes
    }
    routes=route_report=route_kept=route_positions=grouped=separate=serial_bytes=discarded=0
    if (adaptive && (proposals!=calls || short_calls!=expected_short)) fail("unexpected adaptive draft path")
    if (score_prefix && cut && calls && !limits) fail("missing shortlist confidence")
    limits=0
    if (adaptive && !plain) printf "trial=%d short_calls=%d\n",trial,short_calls
    if (prefix && (proposals!=calls || short_calls!=(cut?calls:0))) fail("unexpected prefix draft path")
    if (suffix && (proposals+reused!=calls || (cut && !measured[trial]))) fail("unexpected suffix counts")
    reused=0
    if (panel && proposals!=calls) fail("unexpected proposal count")
    if ((!plain && (!(calls+bypass) || keeps!=baseline[variant])) || (plain && calls)) fail("draft schedule mismatch")
    if (inputs && cut) expected_inputs[trial+1]=6*calls-positions
    if (probe && probes!=(cut ? calls : 0)) fail("unexpected probe count")
    if (live!=((suffix || probe || conservative || inputs || adaptive || first || cap || (trim && cut)) ? calls : 0)) fail("unexpected draft trim schedule")
    if (pack && head!=cut) fail("unexpected pack setting")
    reject=!five && !plain && (suffix || probe || conservative || inputs || adaptive || panel || first || trim || cap || pack || cut)
    if (seen!=reject || (reject && scans!=calls)) fail("unexpected verification path")
    if (!plain) printf "trial=%d ctx_ms=%.2f layers_ms=%.2f head_ms=%.2f\n",trial,context,layers,head_ms
    printf "trial=%d mode=%s tok_s=%.3f calls=%d committed=%d draft_ms=%.2f target_ms=%.2f logits_ms=%.2f recovery_ms=%.2f skipped_rows=%d positions=%d bypass=%d\n",trial,(plain?"plain":suffix?(cut?"suffix":"trim"):probe?(cut?"probe":"trim"):conservative?(cut?(route_width?"route_width":score_prefix?"score_prefix":"conservative"):"trim"):inputs?(cut?"trim_inputs":"trim"):adaptive?(cut?"adaptive":"trim"):prefix?(cut?"prefix3":"six"):cap?(cut?("cap" cap_width):"trim"):five?(cut?"head5":"head6"):panel?(cut?"mlp_attention":"mlp"):first && cut?"skip_first":(first || trim && cut)?"trim":pack && cut?"packed":reject?"reject":"full"),tps,calls,committed,draft,target,logits,recovery,skipped,(live?positions:6*calls),bypass
    trial++
    keeps=""
    poor=expected_short=short_calls=proposals=layers=context=head_ms=0
    probes=reports=bypass=live=positions=seen=scans=skipped=calls=committed=draft=target=logits=recovery=tps=0
}
END {
    if (!bad && trial!=(panel ? 8 : 6)) fail("missing trials")
    if (!bad && inputs && (!seen_inputs[3] || !seen_inputs[4])) fail("missing skipped input counters")
}
' "$dir/log"
