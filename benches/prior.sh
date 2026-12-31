#!/usr/bin/env bash
# Diagnostic upper bound for revisions. Both priors derive from the reference.
set -euo pipefail
umask 077
dir=$(mktemp -d)
trap 'rm -rf "$dir"' EXIT
bin=${QROX_BIN:-target/release/qrox}
threads=${QROX_THREADS:-4}
export QROX_PREDICT=${QROX_PREDICT:-112} QROX_MTP_DRAFT=0 QROX_DRAFT_RATE=0
unset QROX_PRIOR_IDS
plain() {
  QROX_LOOKUP=0 QROX_THREADS="$threads" "$bin" "$1" --generate "$2"
}
plain "$1" "$2" >"$dir/warm"
python3 - "$dir" "$QROX_PREDICT" <<'PY'
import json, pathlib, re, sys
d = pathlib.Path(sys.argv[1])
x = json.loads(re.search(r'^seq=0 ids=(.*)$', (d/'warm').read_text(), re.M)[1])
n = len(x)
if n != int(sys.argv[2]) or n < 64:
    sys.exit("expected a full completion of at least 64 tokens")
a, b, c = n//8, n//3, 2*n//3
edited = x[:a]+[9,10,11]+x[a:b]+x[b+4:c]+[int(x[c]==0)]+x[c+1:]
for name, ids in [('exact', x), ('edited', edited)]:
    (d/name).write_text(' '.join(map(str, ids))+'\n')
PY
for name in exact edited; do
  QROX_LOOKUP=1 QROX_PRIOR_IDS="$dir/$name" QROX_DRAFT_ADAPTIVE=0,1,1,0 \
    QROX_DRAFT36=0,1,1,0 QROX_THREADS="$threads,$threads,$threads,$threads" \
    "$bin" "$1" --generate "$2" >"$dir/$name.log"
done
plain "$1" "$2" >"$dir/plain.log"
python3 - "$dir" <<'PY'
import json, pathlib, re, sys
d = pathlib.Path(sys.argv[1])
ref = list(map(int, (d/'exact').read_text().split()))
for name in ['plain', 'exact', 'edited']:
    s = (d/(name+'.log')).read_text()
    rows = re.findall(r'^seq=0 ids=(.*)$', s, re.M)
    speeds = re.findall(r'\bper_seq_tps=(\S+)', s)
    lookup = re.findall(r'^lookup (.*)$', s, re.M)
    modes = ['plain'] if name == 'plain' else ['6','adaptive36','adaptive36','6']
    if len(rows) != len(modes) or len(speeds) != len(modes):
        sys.exit(f'{name}: missing trials')
    for i, mode in enumerate(modes):
        if json.loads(rows[i]) != ref:
            sys.exit(f'{name} trial {i}: greedy mismatch')
        print('prior', name, mode, speeds[i], 'tok/s', 'matched', len(ref),
              lookup[i] if name != 'plain' else '')
PY
