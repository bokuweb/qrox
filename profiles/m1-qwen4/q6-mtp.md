# Qwen4 UD-Q6_K single-stream CPU checks

M1 Pro, 32 GiB, four CPU threads, external SSD. Both GGUF shards
from unsloth/Qwen4-35B-A3B-GGUF at
`3260a77d6f04ad2a5b227b1915b6a1d148140fad` were SHA-256 checked.
Use layer 40 of the same file as the MTP drafter, a two-bit proposal
shortlist and the unchanged target head. Greedy decoding throughout.
Rates here count 63 timed decode steps after the first of 64 outputs.
These runs cannot establish an EPYC throughput ratio.

## Fixed depth

Before enabling the end-of-request optimization, warm up once with
[story.ids](story.ids) (9 prompt IDs), then launch a fresh process for
each row in order. All outputs matched the Rust greedy reference exactly.
The warmup ran at 6.32 tok/s with 90,984 major faults.

| Draft depth | tok/s | Major faults | Accepted / proposed | Draft ms | Target ms | Logits ms | Recovery ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| Off | 12.60 | 2350 | | | | | |
| 1 | 12.22 | 10511 | 25/34 | 400 | 3849 | 613 | 15 |
| 2 | 11.83 | 11352 | 34/52 | 393 | 4180 | 447 | 31 |
| 2 | 13.85 | 212 | 34/52 | 314 | 3524 | 461 | 29 |
| 1 | 12.51 | 83 | 25/34 | 219 | 3808 | 621 | 19 |
| Off | 10.75 | 6566 | | | | | |

The draft column uses `mtp_draft_ms` and excludes context catch-up.
The last four or three steps used ordinary decode at depths one and two
respectively. Target verification dominates. The spread in page faults
makes a claim based on the best rate unreliable.

## Varying depth

Run from the repository root with a native release build and clean
environment. Set MODEL to the first shard.

```sh
export QROX_THREADS=4 QROX_PREDICT=64
bash benches/mtp_depth.sh "$MODEL" profiles/m1-qwen4/story.ids
QROX_COMPARE_TAIL_PAUSE=1 bash benches/mtp_depth.sh "$MODEL" profiles/m1-qwen4/story.ids
```

The first command warms once then runs depths 0, 1, 2, 5 and the reverse
in one process. It enables live prefixes and end handling. Depth 5 uses
40% first-token and 80% cumulative shortlist confidence thresholds.
All nine story outputs matched. Depth 1 accepted 27/36, depth 2 accepted
36/54, and the confidence policy accepted 30/34 across 29 verification
passes with three bypasses. It discarded 19 scored tails before verification.
These are different sets of proposals. Acceptance alone cannot rank them.

The second command compares the confidence policy with and without
`QROX_MTP_TAIL_PAUSE=1` in ABBA BAAB order after one greedy reference.
After two discarded second guesses it skips two opportunities to extend
the chain. History copies retain priority. The feature is opt-in and
only active with a nonzero prefix threshold. With `QROX_DRAFT_TRACE=1`,
`mtp_depth` groups the costs by actual proposal count, excluding padded
positions. Per-depth times exclude bypasses and ordinary decode. Use
the full decode timer for speed comparisons.

Two story comparisons (median of four trials per setting) yielded:

| Run | Draft ms off → on | Decode tok/s off → on |
|---|---:|---:|
| 1 | 242.58 → 215.18 | 19.91 → 20.13 |
| 2 | 330.64 → 285.25 | 16.36 → 16.21 |

Both passed the 64-ID greedy check. Pausing avoided six extensions but
lost one accepted guess (30 → 29) and needed one extra draft call.
The draft savings did not give a repeatable end-to-end gain. Keep off.

On [parcel.ids](parcel.ids), 97 input IDs, the greedy, depth-2 and
confidence-limited depth-5 outputs also matched for 64 IDs. The latter
two accepted 42/42 and 52/52. Verification calls fell from 21 to 11,
but their total target time was 16.64 and 17.07 s respectively. This
was a single pass with swap pressure and concurrent compilation.
Use it for acceptance and correctness checks only.

## Reference mismatch

CPU llama-server 525dba5, four threads, one slot, context 512, GPU off,
`--no-repack --no-warmup`. Default repacking was stopped during startup
under heavy swap pressure. Three uncached /completion calls using the
same story ID array, greedy sampling, seed 42, ignore_eos and return_tokens
gave 5.50, 14.96 and 15.64 tok/s. All three agreed with the Rust path
for six IDs and differed on the seventh. No speedup at equal quality
can be inferred from this comparison.

Replaying the common prefix in one prefill reproduced the difference.
Append the six IDs `303 6535 11 1017 557 264` to the story input on a
single line. Use the [residual reference procedure](blood-quant.md)
with repacking off. The reference ranked 3777 (18.308361) above 1546
(17.894703). Rust selected 1546 with either grouped or ungrouped input.
Final residual relative L2 was 6.82% by default and 6.11% with
`QROX_Q8_EVEN=1`. Neither change fixed the mismatch. The first layer
had relative error 0.00000032, rising to 0.01082 at zero-based layer 2
and 0.04667 at layer 11. This test does not identify the root cause.

## DFlash2

With the real drafter, `QROX_COMPARE_DFLASH_TRIM=1` and
[the DFlash bench](../../benches/dflash_single.sh), both six-trial
story runs passed the Rust greedy check. Trimming reduced target
positions from 150 to 75 but raised verification calls from 25 to 32
for 58 committed tokens. In the repeat run, plain measured 11.59 and
12.09 tok/s, rejection-only 4.89 and 8.60, and trim 10.94 and 13.29.
The first run drifted from 1.59 to 19.22 tok/s between greedy controls.
There is no stable advantage over ordinary Rust decode in these tests.
