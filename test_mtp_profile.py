import unittest
from pathlib import Path

from compare_replay import replay_trace
from mtp_profile import deep_cut, expert_slots, native_projection_ms, cache_stats, confidence_bins, stage_times, account_for_tail, q8_pass_bytes, continuation, rounds, width_costs, projection_ratio


class MtpProfileTest(unittest.TestCase):
    def test_suffix_extension_is_verified_but_has_no_draft_projection(self):
        lines = ["QROX_MTP_US draft 1 15", "QROX_MTP_US sample 1 1",
                 "QROX_MTP_STEP 0 1 0.9", "QROX_MTP_SUFFIX 1 3",
                 "QROX_MTP_KEPT 1", "QROX_MTP_KEPT_VERIFY 5",
                 "QROX_MTP_US cache 4 12", "QROX_MTP_ACCEPT 0 3"]
        samples = list(rounds(lines))
        self.assertEqual(samples, [([.9, None, None, None], 3)])
        self.assertEqual(stage_times(lines)["accepted"], 16)
        self.assertEqual(cache_stats(lines)["rows"], 4)
        self.assertEqual(q8_pass_bytes(samples, lines)[1], 540344320)
        self.assertEqual(expert_slots(samples, lines)["rows"], 5)
        self.assertEqual(continuation(samples, .8), (0, 0))
        self.assertEqual(continuation(samples, .95), (3, 2))
        self.assertEqual(confidence_bins(samples)[9], [1, 0, 0])
        for bad in ["2 1", "1 0", "1 15"]:
            with self.assertRaises(ValueError):
                list(rounds(lines[:3] + ["QROX_MTP_SUFFIX " + bad] + lines[4:]))

    def test_deep_cut(self):
        samples = [([], 0), ([.5, .8], 2), ([.98, .99, .99, .995], 4),
                   ([1., 1., .98, 1.], 2), ([1., 1., 1., .97], 4)]
        self.assertEqual(deep_cut(samples, .99), (3, 1))
        self.assertEqual(deep_cut(samples, 1.), (5, 3))
        self.assertEqual(deep_cut(samples, .95), (0, 0))

    def test_expert_slots(self):
        samples = [([], 0), ([.99, .97], 0), ([.98, .98], 2)]
        graph = "QROX_VERIFY_GRAPH 3 " + "4"*40
        self.assertEqual(expert_slots(samples, [])["selected"], 2240)
        self.assertEqual(expert_slots(samples, [graph]), dict(rows=7, single_rows=1, full=2240, selected=1280))
        with self.assertRaises(ValueError):
            expert_slots(samples, [graph, "QROX_VERIFY_GRAPH 3 " + "6"*40])
        with self.assertRaises(ValueError):
            expert_slots(samples + [([.9], 1)], [graph])

    def test_retained_verification_row(self):
        events = ["QROX_MTP_US draft 1 10", "QROX_MTP_STEP 0 1 0.9",
                  "QROX_MTP_KEPT 1", "QROX_MTP_KEPT_VERIFY 2", "QROX_MTP_US cache 1 6"]
        self.assertEqual(cache_stats(events), dict(calls=1, rows=1, kept=1))
        for broken in (events[:-1], events[:3]+events[4:], events[:2]+events[3:],
                       events[:-1]+["QROX_MTP_US cache 2 6"]):
            with self.assertRaises(ValueError):
                cache_stats(broken)

    def test_replay_checks_graph_and_history(self):
        lines = ["QROX_MTP_CACHE_GRAPH 2", "QROX_MTP_US cache 2 500",
                 "QROX_MTP_US draft 1 15", "QROX_MTP_US sample 1 1",
                 "QROX_MTP_STEP 0 1 0.9", "QROX_MTP_US cache 2 12",
                 "QROX_MTP_ACCEPT 0 1"]
        ref = replay_trace(lines, 3, False)
        self.assertEqual(ref["median_cache_us"], 12)
        kv = ["QROX_MTP_KV_GRAPH 2"] + lines
        self.assertEqual(ref["history_sha256"], replay_trace(kv, 3, True)["history_sha256"])
        for trace, mode in [(kv, False), (lines, True), (["QROX_MTP_KV_GRAPH 1"]+lines, True)]:
            with self.assertRaises(ValueError):
                replay_trace(trace, 3, mode)
        for change in [("0.9", "0.8"), ("cache 2 12", "cache 1 12")]:
            edited = [line.replace(*change) for line in kv]
            self.assertNotEqual(ref["history_sha256"], replay_trace(edited, 3, True)["history_sha256"])

    def test_native_projection_uses_only_target_widths(self):
        shape = "matrices=413 bytes=2401189888 max_abs=0"
        lines = [f"NativeRows B=1 {shape} base_ms=11 rows_ms=9",
                 f"Stream B=1 {shape} packed_ms=7",
                 f"NativeRows B=1 {shape} base_ms=9 rows_ms=7"]
        lines += [f"VerifyRows B={w} {shape} rows_ms={5*w}" for w in range(2, 6)]
        samples = account_for_tail([([.8, .7], 1), ([], 0)], 5)
        self.assertEqual(native_projection_ms(samples, lines),
                         dict(base=40, native=32, packed=28, native_mtp=31))
        for bad in (lines[:-1], lines*2, [lines[0].replace("max_abs=0", "max_abs=1")] + lines[1:]):
            with self.assertRaises(ValueError):
                native_projection_ms(samples, bad)
        with self.assertRaises(ValueError):
            native_projection_ms([([1]*5, 5)], lines)

    def test_confidence_excludes_unreachable_tokens_from_misses(self):
        bins = confidence_bins([([], 0), ([0.8, 0.8, 1], 1), ([1], 1), ([0, 0.8], 0)])
        self.assertEqual(bins[0], [0, 1, 0])
        self.assertEqual(bins[8], [1, 1, 1])
        self.assertEqual(bins[9], [1, 0, 1])
        self.assertEqual(sum(map(sum, bins)), 6)

    def test_last_token_may_bypass_draft(self):
        samples = [([.9], 1)]
        self.assertEqual(account_for_tail(samples, 3), samples)
        self.assertEqual(account_for_tail(samples, 4), samples + [([], 0)])
        for generated in (2, 5):
            with self.assertRaises(ValueError):
                account_for_tail(samples, generated)

    def test_output_passes_skip_only_draft_cost(self):
        samples = [([.5, .5], 1), ([], 0)]
        self.assertEqual(q8_pass_bytes(samples, []), (4802379776, 2*540344320))
        for head, block in (("q4_0",18), ("q5_0",22)):
            lines = iter(["QROX_MTP_HEAD_GRAPH "+head, "QROX_MTP_VOCAB_GRAPH ja"])
            self.assertEqual(q8_pass_bytes(samples, lines), (4802379776, 2*125440*64*block))
        with self.assertRaises(ValueError):
            q8_pass_bytes(samples, ["QROX_MTP_HEAD_GRAPH q4_0", "QROX_MTP_HEAD_GRAPH q5_0"])
        for head, block in (("q8_0", 34), ("q5_0", 22), ("q4_0", 18)):
            for name, rows in (("ja8", 8192), ("ctx8", 8192), ("ctx16", 16384), ("ctxja", 16384), ("ctxcode", 16384), ("ja16", 16384), ("ja32", 32768)):
                trace = [f"QROX_MTP_VOCAB_GRAPH {name}", "QROX_MTP_HEAD_GRAPH " + head]
                self.assertEqual(q8_pass_bytes(samples, trace), (4802379776, 2*rows*64*block))
        for name, rows in [("ja8", 8192), ("ctx8", 8192), ("ctx16", 16384), ("ctxja", 16384), ("ctxcode", 16384), ("ja16", 16384), ("ja32", 32768), ("ja", 125440), ("65536", 65536), ("131072", 131072)]:
            trace = [f"QROX_MTP_VOCAB_GRAPH {name}"]*3
            self.assertEqual(q8_pass_bytes(samples, trace), (4802379776, 2*rows*2176))
        with self.assertRaises(ValueError):
            q8_pass_bytes(samples, ["QROX_MTP_VOCAB_GRAPH ja", "QROX_MTP_VOCAB_GRAPH 65536"])

    def test_interleaved_sequences(self):
        lines = """QROX_MTP_STEP 1 1 0.30
QROX_MTP_STEP 0 1 0.80
QROX_MTP_STEP 1 2 0.10
QROX_MTP_ACCEPT 0 0
QROX_MTP_ACCEPT 1 2"""
        self.assertEqual(list(rounds(lines.splitlines())), [([.8], 0), ([.3, .1], 2)])

    def test_skip_still_costs_one_target_row(self):
        samples = list(rounds(["QROX_MTP_STEP 0 1 0.9", "QROX_MTP_ACCEPT 0 1",
                               "QROX_MTP_SKIP 0"]))
        self.assertEqual(samples, [([.9], 1), ([], 0)])
        self.assertAlmostEqual(projection_ratio(samples, {1: 10, 2: 13}, 0), 30 / 23)
        with self.assertRaises(ValueError):
            list(rounds(["QROX_MTP_STEP 0 1 0.8", "QROX_MTP_SKIP 0"]))

    def test_prefix_resets_and_keeps_crossing_candidate(self):
        samples = [([.75, .75, .9, .9], 3), ([], 0), ([.625, .9], 2)]
        self.assertEqual(continuation(samples, .625), (0, 0))
        self.assertEqual(continuation(samples, .625, cumulative=True), (2, 1))
        self.assertEqual(q8_pass_bytes(samples, []), (3*2401189888, 6*540344320))

    def test_greedy_mtp4_profile_includes_truncated_proposals(self):
        trace = Path(__file__).parent / "profiles/m1-qwen4/mtp4.trace"
        samples = list(rounds(trace.read_text().splitlines()))
        self.assertEqual(sum(1+n for s,n in samples), 127)
        self.assertEqual(sum(len(s) for s,n in samples), 204)
        self.assertEqual(continuation(samples, .5, cumulative=True), (66, 0))
        self.assertEqual(continuation(samples, .95, cumulative=True), (118, 8))

    def test_only_first_cut_counts(self):
        samples = [([.3, .2, .1], 2), ([.5, .7], 2), ([.4, .6], 0)]
        self.assertEqual(continuation(samples, .5), (3, 1))

    def test_drop_keeps_projection_cost_but_removes_verification_row(self):
        trace = """QROX_MTP_US cache 55 110
QROX_MTP_US draft 1 10
QROX_MTP_US sample 1 1
QROX_MTP_DROP 0 1 0.2
QROX_MTP_US cache 1 4
QROX_MTP_US draft 1 15
QROX_MTP_US sample 1 2
QROX_MTP_STEP 0 1 0.99
QROX_MTP_US draft 1 9
QROX_MTP_US sample 2 3
QROX_MTP_STEP 0 2 0.8
QROX_MTP_US draft 1 12
QROX_MTP_US sample 3 1
QROX_MTP_DROP 0 3 0.45
QROX_MTP_US cache 3 8
QROX_MTP_ACCEPT 0 1""".splitlines()
        samples = list(rounds(trace))
        self.assertEqual(samples, [([], 0), ([.99, .8], 1)])
        self.assertEqual(q8_pass_bytes(samples, trace), (2*2401189888, 4*540344320))
        self.assertEqual(stage_times(trace), dict(cache=12, draft=46, sample=7,
                                                   accepted=17, rejected=12, dropped=24))
        self.assertEqual(cache_stats(trace), dict(calls=2, rows=4, kept=0))
        kept = trace.copy()
        kept[4] = "QROX_MTP_KEPT 1"
        self.assertEqual(cache_stats(kept), dict(calls=1, rows=3, kept=1))
        self.assertEqual(stage_times(kept)["cache"], 8)
        for broken in (kept[:5]+kept[4:], trace[:4]+["QROX_MTP_KEPT 2"], trace+["QROX_MTP_KEPT 1"]):
            with self.assertRaises(ValueError):
                cache_stats(broken)
        for broken in (trace[:-1], trace[2:], ["QROX_MTP_US draft 2 1"]):
            with self.assertRaises(ValueError):
                stage_times(broken)
        with self.assertRaises(ValueError):
            list(rounds(["QROX_MTP_DROP 0 2 0.2"]))

    def test_drop_ends_proposals_until_feedback(self):
        prefix = ["QROX_MTP_STEP 0 1 0.9", "QROX_MTP_DROP 0 2 0.2"]
        for event in ["STEP", "DROP"]:
            with self.assertRaises(ValueError):
                list(rounds(prefix + [f"QROX_MTP_{event} 0 2 0.3", "QROX_MTP_ACCEPT 0 1"]))

    def test_incomplete_log(self):
        with self.assertRaises(ValueError):
            list(rounds(["QROX_MTP_STEP 0 1 0.8"]))

    def test_inconsistent_counts(self):
        with self.assertRaises(ValueError):
            list(rounds(["QROX_MTP_STEP 0 1 0.8", "QROX_MTP_ACCEPT 0 2"]))

    def test_costs_count_bonus_and_trimmed_accepts(self):
        samples = [([.3, .2], 2), ([.5, .7], 0)]
        costs = {1: 10, 2: 13, 3: 17}
        self.assertAlmostEqual(projection_ratio(samples, costs, .5), 30 / 30)
        self.assertAlmostEqual(projection_ratio(samples, costs, 0), 40 / 34)

    def test_sweep_requires_one_complete_stream_per_width(self):
        row = "Stream B=1 matrices=413 bytes=2401189888 packed_ms=10.0"
        self.assertEqual(width_costs([row]), {1: 10})
        for lines in ([row, row], [row.replace("413", "412")], []):
            with self.assertRaises(ValueError):
                width_costs(lines)
