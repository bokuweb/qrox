#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
threads=${1:-8}
reps=${2:-100}
dir=$(mktemp -d "$PWD/build/profile.XXXXXX")
echo "$dir"
compare=${QROX_COMPARE_ROWS:-0}
if [[ ${QROX_COMPARE_TAIL:-0} == 1 ]]; then
    compare=1
    export PROFILE_REFERENCE="$dir"
    trap 'rm -f "$dir"/ref_*' EXIT
fi
if [[ ${QROX_COMPARE_SHARED6:-0} == 1 || ${QROX_COMPARE_SIX:-0} == 1 || ${QROX_COMPARE_ALIGN:-0} == 1 || ${QROX_COMPARE_HOT:-0} == 1 || ${QROX_COMPARE_IQ:-0} == 1 || ${QROX_COMPARE_GROUP:-0} == 1 || ${QROX_COMPARE_LOOK:-0} == 1 || ${QROX_COMPARE_JOIN:-0} == 1 || ${QROX_COMPARE_FOLD:-0} == 1 || ${QROX_COMPARE_DIRECT:-0} == 1 || ${QROX_COMPARE_FACTORS:-0} == 1 || ${QROX_COMPARE_BIAS:-0} == 1 || ${QROX_COMPARE_REUSE:-0} == 1 ]]; then
    [[ $compare == 0 && -z ${QROX_COMPARE_WIDTH:-} ]] || exit 2
    compare=1
    export PROFILE_REFERENCE="$dir"
    trap 'rm -f "$dir"/ref_*' EXIT
fi
if [[ -n ${QROX_COMPARE_WIDTH:-} ]]; then
    [[ $QROX_COMPARE_WIDTH == 6 || $QROX_COMPARE_WIDTH == 8 || $QROX_COMPARE_WIDTH == auto ]] || exit 2
    export PROFILE_PREFILL=1 PROFILE_Q6=1
    compare=1
fi
if [[ $compare == 1 ]]; then
    export QROX_PACK=${QROX_PACK:-1}
    if [[ ${QROX_COMPARE_SPARSE:-0} == 1 ]]; then
        echo "base = six columns, qrox = sparse dispatch ${QROX_SPARSE_MODE:-1}"
    elif [[ ${QROX_COMPARE_CLUSTER:-0} == 1 ]]; then
        echo "base = six columns, qrox = clustered six columns"
    elif [[ ${QROX_COMPARE_SIX:-0} == 1 ]]; then
        echo "base = four columns, qrox = six columns (decode)"
    elif [[ ${QROX_COMPARE_TILE6:-0} == 1 ]]; then
        if [[ ${QROX_COMPARE_VNNI:-0} == 1 ]]; then
            echo "base = Q6 with weight sums, qrox = VNNI correction only, pair6=${QROX_TILE_PAIR6:-0}"
        else
            echo "base = single row, qrox = paired Q6 tiles"
        fi
    elif [[ ${QROX_COMPARE_MINS:-0} == 1 ]]; then
        echo "base = wide with i32 minima, qrox = paired VNNI minima"
    elif [[ ${QROX_COMPARE_MIN:-0} == 1 ]]; then
        echo "base = wide 32, qrox = wide 16"
    elif [[ ${QROX_COMPARE_STRIP:-0} == 1 ]]; then
        echo "base = 32 rows, qrox = 64 rows (gate/up only)"
    elif [[ ${QROX_COMPARE_WIDE:-0} == 1 ]]; then
        echo "base = hot, qrox = wide Expert tiles"
    elif [[ ${QROX_COMPARE_HOT:-0} == 1 ]]; then
        echo "base = auto, qrox = hot Expert tiles"
    elif [[ ${QROX_COMPARE_DIRECT:-0} == 1 ]]; then
        echo "base = grouped, qrox = direct decode (B=6 control)"
        export PROFILE_DECODE=1
    elif [[ ${QROX_COMPARE_IQ:-0} == 1 ]]; then
        if [[ ${QROX_COMPARE_IQ_PAIR:-0} == 1 ]]; then
            echo "base = prebiased IQ4, qrox = paired IQ4"
        elif [[ ${QROX_COMPARE_PREBIAS:-0} == 1 ]]; then
            echo "base = offset IQ4, qrox = prebiased IQ4"
        else
            echo "base = signed IQ4, qrox = offset IQ4"
        fi
        export QROX_IQ4=1
    elif [[ ${QROX_COMPARE_ALIGN:-0} == 1 ]]; then
        echo "base = VPERMT2W, qrox = masked VPALIGNR for Q5_K down"
    elif [[ ${QROX_COMPARE_GROUP:-0} == 1 ]]; then
        echo "base = joined, qrox = joined with grouped bias"
    elif [[ ${QROX_COMPARE_LOOK:-0} == 1 ]]; then
        echo "base = joined, qrox = joined with Q5 down prefetch"
    elif [[ ${QROX_COMPARE_JOIN:-0} == 1 ]]; then
        echo "base = folded, qrox = two scales per word dot"
    elif [[ ${QROX_COMPARE_FOLD:-0} == 1 ]]; then
        echo "base = paired Q4/Q5 factors, qrox = precomputed 32-element sums"
    elif [[ ${QROX_COMPARE_FACTORS:-0} == 1 ]]; then
        echo "base = existing factors, qrox = paired factors and reduction (PROFILE_Q6=${PROFILE_Q6:-0})"
    elif [[ ${QROX_COMPARE_SHARED6:-0} == 1 ]]; then
        echo "base = paired Q6 factors, qrox = shared Q6 correction and scales"
    elif [[ ${QROX_COMPARE_REUSE:-0} == 1 ]]; then
        echo "base = rotated rows, qrox = reused row strips"
    elif [[ ${QROX_COMPARE_BIAS:-0} == 1 ]]; then
        echo "base = packed scalar correction, qrox = packed vector correction"
    elif [[ ${QROX_COMPARE_TAIL:-0} == 1 ]]; then
        echo "base = tiles6, qrox = tail4"
    elif [[ -n ${QROX_COMPARE_WIDTH:-} ]]; then
        echo "base = width 4, qrox = width $QROX_COMPARE_WIDTH"
    else
        echo "base = fixed packed rows, qrox = dynamic packed rows (mode ${QROX_ROW_MODE:-1})"
    fi
fi
for v in base qrox; do
    lib="$PWD/build/$v/bin"
    if [[ $compare == 1 ]]; then lib="$PWD/build/qrox/bin"; fi
    "${CXX:-c++}" -O3 -std=c++17 -Ibuild/upstream/ggml/include profile.cpp -L"$lib" -Wl,-rpath,"$lib" -lggml -lggml-cpu -lggml-base -o "$dir/$v"
done
if [[ $compare != 1 && ${QROX_PACK:-0} == 1 ]]; then
    export PROFILE_REFERENCE="$dir"
    trap 'rm -f "$dir"/ref_*' EXIT
fi
i=0
for v in base qrox qrox base; do
    i=$((i+1))
    if [[ $i == 1 ]]; then export PROFILE_WRITE=1; else unset PROFILE_WRITE; fi
    if [[ $v == qrox && ${QROX_PACK:-0} == 1 ]]; then export PROFILE_PACK=1; else unset PROFILE_PACK; fi
    if [[ ${QROX_COMPARE_SPARSE:-0} == 1 ]]; then
        export PROFILE_PACK=1 QROX_SHARE_SIX=1 QROX_SPARSE_DISPATCH=0
        if [[ $v == qrox ]]; then export QROX_SPARSE_DISPATCH=${QROX_SPARSE_MODE:-1}; fi
    elif [[ ${QROX_COMPARE_CLUSTER:-0} == 1 ]]; then
        export PROFILE_PACK=1 QROX_SHARE_SIX=1 QROX_CLUSTER_SIX=0
        if [[ $v == qrox ]]; then export QROX_CLUSTER_SIX=1; fi
    elif [[ ${QROX_COMPARE_SIX:-0} == 1 ]]; then
        export PROFILE_PACK=1 QROX_SHARE_SIX=0
        if [[ $v == qrox ]]; then export QROX_SHARE_SIX=1; fi
    elif [[ ${QROX_COMPARE_TILE6:-0} == 1 ]]; then
        export PROFILE_PACK=1 QROX_EXPERT_WIDTH=wide
        if [[ ${QROX_COMPARE_VNNI:-0} == 1 ]]; then
            export QROX_TILE_VNNI=0
            if [[ $v == qrox ]]; then export QROX_TILE_VNNI=1; fi
        elif [[ $v == qrox ]]; then export QROX_TILE_PAIR6=1
        else export QROX_TILE_PAIR6=0; fi
    elif [[ ${QROX_COMPARE_MINS:-0} == 1 ]]; then
        export PROFILE_PACK=1 QROX_EXPERT_WIDTH=wide QROX_TILE_MINS=0
        if [[ $v == qrox ]]; then export QROX_TILE_MINS=1; fi
    elif [[ ${QROX_COMPARE_MIN:-0} == 1 ]]; then
        export PROFILE_PACK=1 QROX_EXPERT_WIDTH=wide QROX_TILE_MIN=32
        if [[ $v == qrox ]]; then export QROX_TILE_MIN=16; fi
    elif [[ ${QROX_COMPARE_STRIP:-0} == 1 ]]; then
        export PROFILE_PACK=1 QROX_EXPERT_WIDTH=wide QROX_BENCH_STRIP=32
        if [[ $v == qrox ]]; then export QROX_BENCH_STRIP=64; fi
    elif [[ ${QROX_COMPARE_WIDE:-0} == 1 ]]; then
        export PROFILE_PACK=1 QROX_EXPERT_WIDTH=hot
        if [[ $v == qrox ]]; then export QROX_EXPERT_WIDTH=wide; fi
    elif [[ ${QROX_COMPARE_HOT:-0} == 1 ]]; then
        export PROFILE_PACK=1 QROX_EXPERT_WIDTH=auto
        if [[ $v == qrox ]]; then export QROX_EXPERT_WIDTH=hot; fi
    elif [[ ${QROX_COMPARE_DIRECT:-0} == 1 ]]; then
        export PROFILE_PACK=1 QROX_DIRECT_DECODE=0 QROX_DYNAMIC=0
        if [[ $v == qrox ]]; then export QROX_DIRECT_DECODE=1; fi
    elif [[ ${QROX_COMPARE_IQ:-0} == 1 ]]; then
        export PROFILE_PACK=1 QROX_IQ_OFFSET=0 QROX_IQ_PREBIAS=0
        export QROX_IQ_PAIR=0
        if [[ ${QROX_COMPARE_IQ_PAIR:-0} == 1 ]]; then
            export QROX_IQ_OFFSET=1 QROX_IQ_PREBIAS=1
            if [[ $v == qrox ]]; then export QROX_IQ_PAIR=1; fi
        elif [[ ${QROX_COMPARE_PREBIAS:-0} == 1 ]]; then
            export QROX_IQ_OFFSET=1
            if [[ $v == qrox ]]; then export QROX_IQ_PREBIAS=1; fi
        elif [[ $v == qrox ]]; then
            export QROX_IQ_OFFSET=1
        fi
    elif [[ ${QROX_COMPARE_ALIGN:-0} == 1 ]]; then
        export PROFILE_PACK=1 QROX_ALIGN_WORDS=0
        if [[ $v == qrox ]]; then export QROX_ALIGN_WORDS=1; fi
    elif [[ ${QROX_COMPARE_GROUP:-0} == 1 ]]; then
        export PROFILE_PACK=1 QROX_VECTOR_BIAS=1 QROX_PAIR_FACTORS=1 QROX_FOLD_SUMS=1 QROX_JOIN_SCALES=1 QROX_GROUP_BIAS=0
        if [[ $v == qrox ]]; then export QROX_GROUP_BIAS=1; fi
    elif [[ ${QROX_COMPARE_LOOK:-0} == 1 ]]; then
        export PROFILE_PACK=1 QROX_VECTOR_BIAS=1 QROX_PAIR_FACTORS=1 QROX_FOLD_SUMS=1 QROX_JOIN_SCALES=1 QROX_PAIR_LOOK=0
        if [[ $v == qrox ]]; then export QROX_PAIR_LOOK=1; fi
    elif [[ ${QROX_COMPARE_JOIN:-0} == 1 ]]; then
        export PROFILE_PACK=1 QROX_VECTOR_BIAS=1 QROX_PAIR_FACTORS=1 QROX_FOLD_SUMS=1 QROX_JOIN_SCALES=0
        if [[ $v == qrox ]]; then export QROX_JOIN_SCALES=1; fi
    elif [[ ${QROX_COMPARE_FOLD:-0} == 1 ]]; then
        export PROFILE_PACK=1 QROX_VECTOR_BIAS=1 QROX_PAIR_FACTORS=1 QROX_FOLD_SUMS=0
        if [[ $v == qrox ]]; then export QROX_FOLD_SUMS=1; fi
    elif [[ ${QROX_COMPARE_FACTORS:-0} == 1 ]]; then
        export PROFILE_PACK=1 QROX_VECTOR_BIAS=1 QROX_PAIR_FACTORS=0 QROX_Q6_FACTORS=0
        if [[ $v == qrox ]]; then
            if [[ ${PROFILE_Q6:-0} == 1 ]]; then export QROX_Q6_FACTORS=1
            else export QROX_PAIR_FACTORS=1; fi
        fi
    elif [[ ${QROX_COMPARE_SHARED6:-0} == 1 ]]; then
        export PROFILE_PACK=1 QROX_Q6_FACTORS=1 QROX_Q6_SHARED=0
        if [[ $v == qrox ]]; then export QROX_Q6_SHARED=1; fi
    elif [[ ${QROX_COMPARE_REUSE:-0} == 1 ]]; then
        export PROFILE_PACK=1 QROX_REUSE_ROWS=0 QROX_DYNAMIC=0
        if [[ $v == qrox ]]; then export QROX_REUSE_ROWS=${QROX_REUSE_MODE:-1}; fi
    elif [[ ${QROX_COMPARE_BIAS:-0} == 1 ]]; then
        export PROFILE_PACK=1 QROX_VECTOR_BIAS=0
        if [[ $v == qrox ]]; then export QROX_VECTOR_BIAS=1; fi
    elif [[ ${QROX_COMPARE_TAIL:-0} == 1 ]]; then
        export PROFILE_PACK=1 QROX_EXPERT_WIDTH=tiles6
        if [[ $v == qrox ]]; then export QROX_EXPERT_WIDTH=tail4; fi
    elif [[ -n ${QROX_COMPARE_WIDTH:-} ]]; then
        export PROFILE_PACK=1 QROX_EXPERT_WIDTH=4
        if [[ $v == qrox ]]; then export QROX_EXPERT_WIDTH=$QROX_COMPARE_WIDTH; fi
    elif [[ $compare == 1 ]]; then
        export PROFILE_PACK=1 QROX_DYNAMIC=0
        if [[ $v == qrox ]]; then export QROX_DYNAMIC=${QROX_ROW_MODE:-1}; fi
    fi
    "$dir/$v" "$threads" "$reps" > "$dir/$v.$i.csv"
done
python3 summarize.py "$dir"
