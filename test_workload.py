"""Ranking checks for deterministic generation and six simultaneous extractions."""
import argparse
import contextlib
import io
import unittest
from pathlib import Path
from unittest.mock import patch
import workload
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from workload import prompt_plan, prompt_bytes, prefill_dual_enabled, mtp_head_mode, mtp_vocab_mode, last_prefill_ms, record_prefix, peak_rss_kib, kernel_options, drafting, score, select


def single(mode, rate, digest="same"):
    return dict(parallel=1,mode=mode,single_tps=rate,timings=[{"token_hash":digest}])


def long(mode, seconds, correct=30):
    return dict(parallel=6,mode=mode,seconds=seconds,correct=correct)


def report(rows):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        select(rows)
    return out.getvalue()


class Rankings(unittest.TestCase):
    def test_lookup_comparison(self):
        key = dict(long("qrox", 22), retrieved_docs=6, input_tokens=819, critical_prompt_ms=None)
        for base in (long("base", 133), dict(long("base", 50), retrieved_docs=5)):
            with self.assertRaisesRegex(ValueError, "retrieval counts"):
                report([base, key])
        summary = report([dict(key, mode="base", seconds=40), key])
        self.assertIn("retrieved_docs=6/6", summary)
        self.assertIn("input_tokens=819", summary)

    def test_joint_order(self):
        items = [dict(index=i, content=str(i)) for i in range(6)]
        self.assertEqual(workload.ordered_completions(items[::-1], 6), items)
        malformed = ({}, None, {"index": True}, {"index": 2}, {"index": -1}, {"index": 6})
        cases = [items[:-1], items + items, {}] + [items[:-1] + [item] for item in malformed]
        for bad in cases:
            with self.subTest(bad=bad), self.assertRaises(RuntimeError):
                workload.ordered_completions(bad, 6)

    def test_joint_timing(self):
        row = dict(mode="qrox", parallel=6, joint_six=True, seconds=100, correct=30,
                   critical_prompt_ms=None, critical_decode_ms=None,
                   timings=[dict(predicted_ms=2) for _ in range(6)])
        self.assertIsNone(last_prefill_ms(row))
        self.assertNotIn("estimated_last_prefill", report([row]))
        with self.assertRaisesRegex(ValueError, "submissions"):
            report([row, dict(row, mode="base", joint_six=False)])

    def test_keep_verify_requires_serial_mtp(self):
        for flags in (["--modes", "mtp4"], ["--single-only", "--modes", "base"],
                      ["--single-only", "--modes", "mtp4", "--mtp-survey"]):
            with patch("sys.argv", ["workload.py", "a", "b", "--mtp-keep-verify", *flags]), \
                    contextlib.redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit):
                workload.main()
            self.assertIn("--mtp-keep-verify requires", err.getvalue())

    def test_verify_plan_requires_serial_mtp(self):
        for flags in (["--modes", "mtp4"], ["--single-only", "--modes", "base"],
                      ["--single-only", "--modes", "mtp4", "cascade"],
                      ["--single-only", "--modes", "mtp4", "--mtp-survey"]):
            argv = ["workload.py", "a", "b", "--verify-plan", "6"*40, *flags]
            with patch("sys.argv", argv), contextlib.redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit):
                workload.main()
            self.assertIn("--verify-plan requires", err.getvalue())

    def test_invalid_mtp_prefix(self):
        with patch("sys.argv", ["workload.py", "a", "b", "--mtp-prefix", "0"]), \
                contextlib.redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit):
            workload.main()
        self.assertIn("--mtp-prefix must be", err.getvalue())

    def test_deep_min_validation(self):
        for value in ("nan", "0", "-1", "1.1", ".999"):
            flags = ["--mtp-deep-min", value]
            if value == ".999":
                flags += ["--single-only", "--modes", "mtp4", "--mtp-survey"]
            with patch("sys.argv", ["workload.py", "a", "b", *flags]), \
                    contextlib.redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit):
                workload.main()
            self.assertIn("--mtp-survey requires" if value == ".999" else "--mtp-deep-min must", err.getvalue())

    def test_decode_tiles_require_two_blocks(self):
        env = {"QROX_Q8_DECODE_BLOCKS": "1", "QROX_Q8_DECODE_TILES": "4"}
        self.assertEqual(workload.decode_tiles(413, env), 4)
        self.assertEqual(workload.decode_tiles(0, env), 0)
        for key, value in (("DECODE_ASM", "1"), ("DECODE_BLOCKS", "0"), ("FOUR", "1"),
                           ("DUAL", "1"), ("DUAL", "small"), ("DECODE_TILES", "3")):
            self.assertEqual(workload.decode_tiles(413, {**env, "QROX_Q8_" + key: value}), 0)
        self.assertEqual(workload.decode_tiles(413, dict(env, QROX_SPLIT="1")), 0)
        self.assertEqual(workload.decode_tiles(413, dict(env, QROX_Q8_DECODE_TILES="2")), 2)

    def test_prefill_dual_settings(self):
        enabled = {"QROX_Q8_PREFILL_DUAL": "1"}
        self.assertTrue(prefill_dual_enabled(412, enabled))
        self.assertTrue(prefill_dual_enabled(412, {"QROX_Q8_PREFILL_DUAL": "packed"}))
        self.assertTrue(prefill_dual_enabled(412, {"QROX_Q8_PREFILL_DUAL": "panel"}))
        self.assertTrue(prefill_dual_enabled(412, {"QROX_Q8_PREFILL_DUAL": "registers"}))
        self.assertTrue(prefill_dual_enabled(412, {"QROX_Q8_PREFILL_DUAL": "quad"}))
        self.assertTrue(prefill_dual_enabled(412, {"QROX_Q8_PREFILL_DUAL": "quad256"}))
        self.assertFalse(prefill_dual_enabled(412, {"QROX_Q8_PREFILL_DUAL": "other"}))
        self.assertFalse(prefill_dual_enabled(0, enabled))
        self.assertFalse(prefill_dual_enabled(412, {}))
        for key, value in (("WIDTH", "4"), ("PANEL", "1"), ("INTERLEAVE", "1"),
                           ("INTERLEAVE", "group")):
            with self.subTest(key=key, value=value):
                self.assertFalse(prefill_dual_enabled(412, {**enabled, "QROX_Q8_" + key: value}))


    def test_head_mode(self):
        for head in ("q4_0", "q5_0"):
            env = {"QROX_MTP_HEAD": head}
            self.assertEqual(mtp_head_mode(["draft-mtp"], env), head)
            self.assertIsNone(mtp_head_mode([], env))
        with self.assertRaises(ValueError):
            mtp_head_mode(["draft-mtp"], {"QROX_MTP_HEAD": "q4"})

    def test_vocab_limit_only_applies_to_mtp(self):
        spec = ["draft-mtp"]
        self.assertIsNone(mtp_vocab_mode(spec, {}))
        self.assertIsNone(mtp_vocab_mode(["ngram-simple"], {"QROX_MTP_VOCAB":"65536"}))
        for n in ("65536", "131072", "ja", "ja8", "ctx8", "ctx16", "ctxja", "ctxcode", "ja16", "ja32"):
            self.assertEqual(mtp_vocab_mode(spec, {"QROX_MTP_VOCAB":str(n)}), n)
        with self.assertRaises(ValueError):
            mtp_vocab_mode(spec, {"QROX_MTP_VOCAB":"65536oops"})

    def test_prefill_includes_queue_delay(self):
        self.assertIsNone(last_prefill_ms({"timings": [{"predicted_ms": 20}]}))
        row = {"timings": [{"completed_ms": 120, "predicted_ms": 40},
                           {"completed_ms": 110, "predicted_ms": 10}]}
        self.assertEqual(last_prefill_ms(row), 100)

    def test_prompt_bytes(self):
        jobs = [{"prompt": "日本語", "expected": {"key": "secret"}}, {"prompt": "other"}]
        self.assertEqual(prompt_bytes(jobs), "日本語\0other".encode())
        for text in ("", "a\0b"):
            with self.assertRaises(ValueError):
                prompt_bytes([{"prompt": text}])

    def test_process_peak(self):
        with TemporaryDirectory() as root:
            path = Path(root) / "1"
            path.mkdir()
            self.assertIsNone(peak_rss_kib(1, Path(root)))
            (path / "status").write_text("VmRSS: 15 kB\nVmHWM:  27 kB\n")
            self.assertEqual(peak_rss_kib(1, Path(root)), 27)

    def test_target_shortlist_is_opt_in_and_unranked(self):
        args = SimpleNamespace(pack_copy=False, pack_mtp=False, dense_spec=False)
        for mode in ("base", "qrox", "mtp4", "code128"):
            self.assertEqual(kernel_options(args, mode)["QROX_TARGET_CODE"], str(int(mode == "code128")))
        self.assertIn("best=base", report([single("base", 1), single("code128", 10)]))

    def test_mapping_and_full_row_control(self):
        args = SimpleNamespace(pack_copy=False, pack_mtp=False, dense_spec=False)
        for value in ("gate", "down", "all"):
            opts = kernel_options(args, "map-"+value)
            self.assertEqual(opts, dict(kernel_options(args, "qrox"), QROX_MAP_EXPERTS=value))
            row = single("map-"+value, 12)
            self.assertNotIn("best=map-", report([row]))
            self.assertIn("best=map-", report([single("base", 10), row]))
            self.assertIn("best=base", report([single("base", 10, "other"), row]))
        self.assertEqual(kernel_options(args, "head-rows"),
                         dict(kernel_options(args, "head-signrows"), QROX_GREEDY_HEAD="rows-full"))

    def test_verify_head(self):
        args = SimpleNamespace(pack_copy=False, pack_mtp=False, dense_spec=False)
        for name in ("verify-rows", "verify-signrows"):
            self.assertEqual(drafting(name), drafting("mtp4"))
            opts = kernel_options(args, name)
            self.assertEqual(opts["QROX_Q8"], "test-output")
            self.assertEqual(opts["QROX_GREEDY_HEAD"], "rows-full" if name=="verify-rows" else name)
        self.assertIn("best=base", report([single("base", 1), single("verify-signrows", 10)]))

    def test_screened_head(self):
        args = SimpleNamespace(pack_copy=False, pack_mtp=False, dense_spec=False)
        for mode in ("head-half", "screen4", "screen6"):
            opts = kernel_options(args, mode)
            self.assertEqual(opts["QROX_GREEDY_HEAD"], "half")
            self.assertEqual(opts["QROX_SKIP_LOGITS"], "0")
            self.assertEqual(opts["QROX_Q8"], "test-output" if mode=="head-half" else "1")
            self.assertIn("best=base", report([single("base", 1), single(mode, 10)]))
        for prefix in ("768", "832", "896", "cascade", "sign", "signrows"):
            for variant in ("head", "screen4", "screen6"):
                mode = f"{variant}-{prefix}"
                opts = kernel_options(args, mode)
                self.assertEqual(opts["QROX_GREEDY_HEAD"], prefix)
                self.assertEqual(opts["QROX_Q8"], "test-output" if variant == "head" else "1")
                self.assertEqual(opts["QROX_SKIP_LOGITS"], "0")
                self.assertIn("best=base", report([single("base", 1), single(mode, 10)]))
        for mode in ("head-full", "qrox", "epyc4", "epyc6"):
            self.assertEqual(kernel_options(args, mode)["QROX_GREEDY_HEAD"], "0")

    def test_decode_plan(self):
        plan = workload.decode_plan("23456788"*5)
        for bad in ("2"*39, "8"*41, "1"*40, "x"*40):
            with self.assertRaises(argparse.ArgumentTypeError):
                workload.decode_plan(bad)
        args = SimpleNamespace(pack_copy=False, pack_mtp=False, dense_spec=False, decode_plan=plan)
        self.assertEqual(kernel_options(args, "base")["QROX_DECODE_PLAN"], "")
        self.assertEqual(kernel_options(args, "epyc4")["QROX_DECODE_PLAN"], plan)
        result = report([single("base", 5), dict(single("qrox", 10), decode_plan=plan)])
        self.assertIn("best=base", result)
        self.assertIn("approximate decode routing", result)

    def test_verify_plan(self):
        plan = "8587875567788886888788888887766676656668"
        args = SimpleNamespace(pack_copy=False, pack_mtp=False, dense_spec=False, verify_plan=plan)
        self.assertEqual(kernel_options(args, "base")["QROX_VERIFY_PLAN"], "")
        self.assertEqual(kernel_options(args, "mtp4")["QROX_VERIFY_PLAN"], plan)
        self.assertEqual(kernel_options(args, "mtp4")["QROX_DECODE_PLAN"], "")
        result = report([single("base", 5), dict(single("mtp4", 10), verify_plan=plan)])
        self.assertIn("best=base", result)
        self.assertIn("approximate decode routing", result)

    def test_decode_mass(self):
        args = SimpleNamespace(pack_copy=False, pack_mtp=False, dense_spec=False)
        self.assertEqual(kernel_options(args, "qrox")["QROX_DECODE_MASS"], "100")
        args.decode_mass = 80
        self.assertEqual(kernel_options(args, "base")["QROX_DECODE_MASS"], "100")
        for mode in ("qrox", "teams4", "screen6"):
            self.assertEqual(kernel_options(args, mode)["QROX_DECODE_MASS"], "80")
        result = report([single("base", 5), dict(single("qrox", 10), decode_mass=80)])
        self.assertIn("best=base", result)
        self.assertIn("approximate decode routing", result)
        with patch("sys.argv", ["workload.py", "a", "b", "--decode-mass", "90", "--modes", "mtp4"]), \
                contextlib.redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit):
            workload.main()
        self.assertIn("non-speculative", err.getvalue())

    def test_skip_blocks(self):
        for v in ("", "0", "0,1", "39", "-1", "1,", "01", "1,2,1"):
            with self.assertRaises(argparse.ArgumentTypeError):
                workload.skip_blocks(v)
        args = SimpleNamespace(pack_copy=False, pack_mtp=False, dense_spec=False, skip_blocks=None)
        self.assertEqual(kernel_options(args, "qrox")["QROX_SKIP_BLOCKS"], "")
        args.skip_blocks = workload.skip_blocks("38,10,2")
        self.assertEqual(kernel_options(args, "qrox")["QROX_SKIP_BLOCKS"], "2,10,38")
        self.assertEqual(kernel_options(args, "base")["QROX_SKIP_BLOCKS"], "")
        for regular, fast in ((long("base", 15), long("qrox", 9)),
                              (single("base",5), single("qrox",10))):
            result = report([regular, dict(fast, skip_blocks="1,2")])
            self.assertIn("best=base", result)
            self.assertIn("skips whole model blocks", result)

    def test_prompt_skip_ffn(self):
        for v in ("", "0,0", "39", "-1", "1,", "01", "3 4", "1,2,1"):
            with self.assertRaises(argparse.ArgumentTypeError):
                workload.ffn_layers(v)
        args = SimpleNamespace(pack_copy=False, pack_mtp=False, dense_spec=False, prompt_skip_ffn=None)
        self.assertEqual(kernel_options(args, "qrox")["QROX_PROMPT_SKIP_FFN"], "")
        args.prompt_skip_ffn = workload.ffn_layers("38,10,2,0")
        self.assertEqual(kernel_options(args, "qrox")["QROX_PROMPT_SKIP_FFN"], "0,2,10,38")
        self.assertEqual(kernel_options(args, "base")["QROX_PROMPT_SKIP_FFN"], "")
        result = report([long("base", 15), dict(long("qrox", 9), prompt_skip_ffn="1,2")])
        self.assertIn("best=base", result)
        self.assertIn("skips prompt FFN", result)

    def test_prompt_plan(self):
        plan = prompt_plan("2468"*10)
        for bad in ("", plan[:-1], plan+"8", "0"+plan[1:], " "+plan[1:]):
            with self.assertRaises(argparse.ArgumentTypeError):
                prompt_plan(bad)
        args = SimpleNamespace(pack_copy=False, pack_mtp=False, dense_spec=False, prompt_plan=plan)
        self.assertEqual(kernel_options(args, "base")["QROX_PROMPT_PLAN"], "")
        for mode in ("qrox", "teams4", "screen6"):
            self.assertEqual(kernel_options(args, mode)["QROX_PROMPT_PLAN"], plan)
        result = report([long("base", 15), dict(long("qrox", 9), prompt_plan=plan, critical_prompt_ms=None)])
        self.assertIn("best=base", result)
        self.assertIn("approximate prompt routing", result)
        self.assertIn(plan, result)

    def test_prompt_history(self):
        args = SimpleNamespace(pack_copy=False, pack_mtp=False, dense_spec=False, prompt_history=2)
        for mode in ("qrox", "epyc4", "epyc6"):
            self.assertEqual(kernel_options(args, mode)["QROX_PROMPT_HISTORY"], "2")
        self.assertEqual(kernel_options(args, "base")["QROX_PROMPT_HISTORY"], "0")
        self.assertEqual(kernel_options(args, "qrox")["QROX_HISTORY_MASS"], "0")
        args.history_mass = 50
        self.assertEqual(kernel_options(args, "qrox")["QROX_HISTORY_MASS"], "50")
        self.assertEqual(kernel_options(args, "base")["QROX_HISTORY_MASS"], "0")
        result = report([long("base", 15), dict(long("qrox", 9), prompt_history=2, history_mass=50, critical_prompt_ms=None)])
        self.assertIn("history_mass=50", result)
        self.assertIn("prompt_history=2", result)
        self.assertIn("best=base", result)

    def test_prompt_shared(self):
        args = SimpleNamespace(pack_copy=False, pack_mtp=False, dense_spec=False, prompt_shared=2)
        for mode in ("qrox", "epyc4", "epyc6"):
            self.assertEqual(kernel_options(args, mode)["QROX_PROMPT_SHARED"], "2")
        self.assertEqual(kernel_options(args, "base")["QROX_PROMPT_SHARED"], "0")
        result = report([long("base", 15), dict(long("qrox", 9), prompt_shared=2, critical_prompt_ms=None)])
        self.assertIn("prompt_shared=2", result)
        self.assertIn("best=base", result)

    def test_prompt_experts(self):
        args = SimpleNamespace(pack_copy=False, pack_mtp=False, dense_spec=False)
        self.assertEqual(kernel_options(args, "qrox")["QROX_PROMPT_EXPERTS"], "8")
        args.prompt_experts = 4
        self.assertEqual(kernel_options(args, "base")["QROX_PROMPT_EXPERTS"], "8")
        for mode in ("qrox", "teams4", "screen6"):
            self.assertEqual(kernel_options(args, mode)["QROX_PROMPT_EXPERTS"], "4")
        result = report([long("base", 15), dict(long("qrox", 9), prompt_experts=4)])
        self.assertIn("best=base", result)
        self.assertIn("approximate prompt routing", result)

    def test_kernel_combinations(self):
        args = SimpleNamespace(pack_copy=True, pack_mtp=False, dense_spec=True)
        for mode, flags in {"base":"00", "qrox":"00", "pack":"10", "dense":"01",
                            "body":"01", "body4":"11", "dense4":"11","q4only":"10", "combined":"11", "mtp2":"01", "cascade":"11", "copy8":"11"}.items():
            env = kernel_options(args, mode)
            self.assertEqual(env["QROX_SKIP_LOGITS"], str(int(mode in ("body","body4"))))
            self.assertEqual(env["QROX_Q4"] == "only", mode in ("q4only","body4","dense4"))
            self.assertEqual(env["QROX_PACK"] + env["QROX_Q8"], flags, mode)

    def test_expert_width(self):
        args = SimpleNamespace(pack_copy=False, pack_mtp=False, dense_spec=False)
        self.assertEqual(kernel_options(args, "singleton4")["QROX_EXPERT_WIDTH"], "4")
        for width in ("6","8","auto","hybrid","pairs","tiles6","down6","skew"):
            args.expert_width = width
            for mode in ("singleton4","gate6-singleton","dynamic"):
                self.assertEqual(kernel_options(args, mode)["QROX_EXPERT_WIDTH"], str(width))
            for mode in ("base","dense","qrox"):
                self.assertEqual(kernel_options(args, mode)["QROX_EXPERT_WIDTH"], "4")

    def test_native_q5(self):
        args = SimpleNamespace(pack_copy=False, pack_mtp=False, dense_spec=False, with_body=True)
        for suffix, baseline in (("4", "all4"), ("6", "pack6")):
            packed = kernel_options(args, baseline)
            self.assertEqual(packed["QROX_NATIVE5"], "0")
            for prefix, flag in (("native", "1"), ("singleton", "stock")):
                self.assertEqual(kernel_options(args, prefix + suffix),
                                 dict(packed, QROX_NATIVE5=flag))

    def test_hc_rows(self):
        args = SimpleNamespace(pack_copy=False, pack_mtp=False, dense_spec=False)
        self.assertEqual(kernel_options(args, "qrox")["QROX_HC_ROWS"], "0")
        args.hc_rows = True
        for mode in ("qrox", "epyc4", "epyc6"):
            self.assertEqual(kernel_options(args, mode)["QROX_HC_ROWS"], "1")
        self.assertEqual(kernel_options(args, "base")["QROX_HC_ROWS"], "0")

    def test_qsa_all(self):
        args = SimpleNamespace(pack_copy=False, pack_mtp=False, dense_spec=False)
        self.assertEqual(kernel_options(args, "qrox")["QROX_QSA_ALL"], "0")
        args.qsa_all = True
        for mode in ("qrox", "epyc4", "epyc6"):
            self.assertEqual(kernel_options(args, mode)["QROX_QSA_ALL"], "1")
        self.assertEqual(kernel_options(args, "base")["QROX_QSA_ALL"], "0")

    def test_reuse_q8(self):
        args = SimpleNamespace(pack_copy=False, pack_mtp=False, dense_spec=False)
        self.assertEqual(kernel_options(args, "qrox")["QROX_REUSE_Q8"], "0")
        args.reuse_q8 = True
        self.assertEqual(kernel_options(args, "qrox")["QROX_REUSE_Q8"], "1")
        self.assertEqual(kernel_options(args, "base")["QROX_REUSE_Q8"], "0")

    def test_prompt_projection_requires_execution(self):
        ready = b"QROX_PROMPT_Q4_READY 30 424673280\n"
        op = b"QROX_OP MM_q4_0_2048x12288 30 1000\n"
        self.assertEqual(workload.check_prompt_q4(ready + op + op), 2)
        for bad in (ready, op, ready + ready + op, ready + op.replace(b" 30 ", b" 29 ")):
            with self.assertRaises(RuntimeError):
                workload.check_prompt_q4(bad)

    def test_prompt_projection_separate_from_ranking(self):
        args = SimpleNamespace(pack_copy=False, pack_mtp=False, dense_spec=False)
        self.assertEqual(kernel_options(args, "qrox")["QROX_PROMPT_Q4"], "0")
        args.prompt_q4 = True
        self.assertEqual(kernel_options(args, "base")["QROX_PROMPT_Q4"], "0")
        self.assertEqual(kernel_options(args, "hint48")["QROX_PROMPT_Q4"], "1")
        result = report([long("base", 40), dict(long("qrox", 10), prompt_q4=True)])
        self.assertIn("uses Q4 prompt projections. Excluded", result)

    def test_shared_q6_changes_only_scale_reuse(self):
        args = SimpleNamespace(pack_copy=False, pack_mtp=False, dense_spec=False)
        for bits in ("4", "6"):
            ref = kernel_options(args, "epyc" + bits)
            self.assertEqual(ref["QROX_Q6_FACTORS"], "1")
            self.assertEqual(kernel_options(args, "shared" + bits), {**ref, "QROX_Q6_SHARED": "1"})
            self.assertEqual(drafting("shared" + bits), ([], []))

    def test_dotpair_changes_only_selected_projection(self):
        args = SimpleNamespace(pack_copy=False, pack_mtp=False, dense_spec=False)
        for bits in ("4", "6"):
            ref = kernel_options(args, "registers" + bits)
            for mode, key in (("dotpair", "QROX_Q8_PREFILL_DUAL"), ("sixpair", "QROX_Q8_SIX_DUAL")):
                opts = kernel_options(args, mode + bits)
                self.assertEqual(opts, {**ref, key: "dotpair"})
                self.assertTrue(prefill_dual_enabled(412, opts))
                self.assertEqual(drafting(mode + bits), ([], []))

    def test_epyc_hint_uses_identical_kernels_to_unhinted_control(self):
        args = SimpleNamespace(pack_copy=False, pack_mtp=False, dense_spec=False)
        for bits in ("4", "6"):
            hint = f"epyc{bits}-hint48"
            control = f"registers{bits}"
            self.assertIn(hint, workload.HINT_MODES)
            self.assertNotIn(control, workload.HINT_MODES)
            self.assertEqual(drafting(hint), drafting("hint48"))
            self.assertEqual(drafting(control), ([], []))
            opts = kernel_options(args, hint)
            self.assertEqual(opts, kernel_options(args, control))
            expected = kernel_options(args, f"epyc{bits}")
            expected.update(QROX_SHARE_SIX="1", QROX_Q8_PREFILL_DUAL="registers")
            self.assertEqual(opts, expected)
            for key in ("QROX_PACK", "QROX_Q8", "QROX_Q6"):
                self.assertEqual(opts[key], "1")

    def test_active_rows_requires_opt_in_and_excludes_base(self):
        args = SimpleNamespace(pack_copy=False, pack_mtp=False, dense_spec=False)
        for mode in ("base", "hint48", "epyc4"):
            self.assertEqual(kernel_options(args, mode)["QROX_ACTIVE_ROWS"], "0")
        args.active_rows = True
        for mode in ("base", "hint48", "epyc4"):
            self.assertEqual(kernel_options(args, mode)["QROX_ACTIVE_ROWS"], str(int(mode != "base")))

    def test_ple_cache_needs_native_and_implies_reuse(self):
        args = SimpleNamespace(pack_copy=False, pack_mtp=False, dense_spec=False, ple_cache=True)
        for mode, enabled in (("base","0"), ("qrox","1"), ("epyc4","1")):
            opts = kernel_options(args, mode)
            self.assertEqual(opts["QROX_PLE_CACHE"], enabled)
            self.assertEqual(opts["QROX_PLE_REUSE"], enabled)
        args.bf16 = True
        self.assertEqual(kernel_options(args, "epyc4")["QROX_PLE_CACHE"], "0")

    def test_ple_reuse_native_and_packed_exclude_base(self):
        args = SimpleNamespace(pack_copy=False, pack_mtp=False, dense_spec=False, ple_reuse=True)
        self.assertEqual(kernel_options(args, "qrox")["QROX_PLE_REUSE"], "1")
        args.bf16 = True
        self.assertEqual(kernel_options(args, "base")["QROX_PLE_REUSE"], "0")
        self.assertEqual(kernel_options(args, "epyc4")["QROX_PLE_REUSE"], "1")
        args.ple_reuse = False
        self.assertEqual(kernel_options(args, "epyc4")["QROX_PLE_REUSE"], "0")

    def test_align4_only_changes_word_packing(self):
        args = SimpleNamespace(pack_copy=False, pack_mtp=False, dense_spec=False)
        base = kernel_options(args, "epyc4")
        self.assertNotIn("QROX_ALIGN_WORDS", base)
        self.assertEqual(kernel_options(args, "align4"), dict(base, QROX_ALIGN_WORDS="1"))

    def test_share_six(self):
        args = SimpleNamespace(pack_copy=False, pack_mtp=False, dense_spec=False)
        for suffix in ("4", "6"):
            base = kernel_options(args, "epyc"+suffix)
            self.assertEqual(kernel_options(args, "share"+suffix), dict(base, QROX_SHARE_SIX="1"))

    def test_cluster_six(self):
        args = SimpleNamespace(pack_copy=False, pack_mtp=False, dense_spec=False)
        for suffix in ("4", "6"):
            base = kernel_options(args, "share"+suffix)
            self.assertNotIn("QROX_CLUSTER_SIX", base)
            self.assertEqual(kernel_options(args, "cluster"+suffix), dict(base, QROX_CLUSTER_SIX="1"))

            self.assertEqual(kernel_options(args, "sparse"+suffix), dict(base, QROX_SPARSE_DISPATCH="1"))

    def test_epyc_presets(self):
        args = SimpleNamespace(pack_copy=False, pack_mtp=False, dense_spec=False)
        for mode, four in (("epyc4", "1"), ("epyc6", "0")):
            env = kernel_options(args, mode)
            self.assertEqual((env["QROX_Q4"], env["QROX_IQ4"]), (four, four))
            self.assertEqual(env["QROX_IQ_OFFSET"], four)
            self.assertEqual(env["QROX_IQ_PREBIAS"], four)
            self.assertEqual(env["QROX_IQ_PAIR"], four)
            self.assertEqual(env["QROX_EXPERT_WIDTH"], "auto")
            self.assertEqual(kernel_options(args, mode.replace("epyc", "krange")),
                             dict(env, QROX_Q8_BATCH_QUANT="k6"))
            for width in ("hot", "wide"):
                self.assertEqual(kernel_options(args, mode.replace("epyc", width)),
                                 dict(env, QROX_EXPERT_WIDTH=width))
            self.assertEqual(kernel_options(args, mode.replace("epyc", "tile")),
                             dict(env, QROX_EXPERT_WIDTH="wide", QROX_TILE_VNNI="1"))
            self.assertEqual(kernel_options(args, mode.replace("epyc", "teams")),
                             dict(env, QROX_EXPERT_WIDTH="wide", QROX_TILE_VNNI="1", QROX_TILE_TEAMS="1"))
            self.assertEqual(kernel_options(args, mode.replace("epyc", "mins")),
                             dict(env, QROX_EXPERT_WIDTH="wide", QROX_TILE_VNNI="1", QROX_TILE_MINS="1"))
            self.assertEqual(env["QROX_Q8_PREFILL_DUAL"], "packed")
            for flag in ("PACK", "Q6", "Q6_FACTORS", "Q8", "CONTIGUOUS", "Q8_DECODE_BLOCKS",
                         "Q8_SIX_DUAL", "FOLD_SUMS", "JOIN_SCALES", "PAIR_LOOK", "GROUP_BIAS"):
                self.assertEqual(env["QROX_" + flag], "1")
            self.assertEqual(env["QROX_SKIP_LOGITS"], "0")
        self.assertEqual(kernel_options(args, "base")["QROX_PACK"], "0")

    def test_longer_draft_limit(self):
        self.assertEqual(drafting("mtp7"), (["draft-mtp"], ["--spec-draft-n-max", "7"]))

    def test_epyc_draft(self):
        args = SimpleNamespace(pack_copy=False, pack_mtp=False, dense_spec=False)
        for mode in ("draft4", "draft6"):
            self.assertEqual(drafting(mode), drafting("mtp4"))
            env = kernel_options(args, mode)
            self.assertEqual(env["QROX_MTP_VOCAB"], "ctx16")
            self.assertEqual(env["QROX_SKIP_LOGITS"], "1")
            gather = mode.replace("draft", "gather")
            self.assertEqual(drafting(gather), drafting(mode))
            self.assertEqual(drafting(gather+"-share"), drafting(mode))
            self.assertEqual(kernel_options(args, gather+"-share"),
                             dict(env, QROX_SKIP_LOGITS="0", QROX_SHARE_SIX="1"))
            self.assertEqual(drafting(gather+"-signrows"), drafting(mode))
            self.assertEqual(kernel_options(args, gather+"-signrows"),
                             dict(env, QROX_SKIP_LOGITS="0", QROX_GREEDY_HEAD="verify-signrows"))
            self.assertEqual(kernel_options(args, gather), dict(env, QROX_SKIP_LOGITS="0"))
            self.assertEqual(env["QROX_Q8_VERIFY_BLOCKS"], "two")
            self.assertEqual(env["QROX_Q4"], str(int(mode == "draft4")))
            for flag in ("PACK", "Q8", "VERIFY_ROWS", "VERIFY_FUSED", "MTP_KEEP_FIRST", "MTP_CACHE_ONLY"):
                self.assertEqual(env["QROX_" + flag], "1")

    def test_tiled_four(self):
        args = SimpleNamespace(pack_copy=False, pack_mtp=False, dense_spec=False, expert_width="hybrid")
        self.assertEqual(kernel_options(args, "tiled4"),
                         dict(kernel_options(args, "singleton4"), QROX_NATIVE4="stock"))
        for mode in ("singleton4", "gate6-singleton", "base"):
            self.assertEqual(kernel_options(args, mode)["QROX_NATIVE4"], "0")

    def test_native_gate(self):
        args = SimpleNamespace(pack_copy=False, pack_mtp=False, dense_spec=False)
        for mode, flag in (("gate6", "1"), ("gate6-singleton", "stock")):
            self.assertEqual(kernel_options(args, mode),
                             dict(kernel_options(args, "singleton6"), QROX_NATIVE6_GATE=flag))
        self.assertEqual(kernel_options(args, "base")["QROX_NATIVE6_GATE"], "0")

    def test_q6(self):
        args = SimpleNamespace(pack_copy=False, pack_mtp=False, dense_spec=False)
        mixed = kernel_options(args, "mixed")
        self.assertEqual([mixed[k] for k in ("QROX_PACK","QROX_Q4","QROX_Q6")], ["1"]*3)
        self.assertEqual(dict(mixed, QROX_IQ4="1"), kernel_options(args, "all4"))
        self.assertEqual(dict(mixed, QROX_IQ4="1", QROX_Q4="only"),
                         kernel_options(args, "selective4"))
        for mode in ("q6only","pack6","dense6","body6"):
            env = kernel_options(args, mode)
            self.assertEqual(env["QROX_Q6"], "1" if mode=="pack6" else "only")
            self.assertEqual(env["QROX_Q4"], "0")
            self.assertEqual(env["QROX_PACK"], "1")
            self.assertEqual(env["QROX_Q8"], str(int(mode in ("dense6","body6"))))
            self.assertEqual(env["QROX_SKIP_LOGITS"], str(int(mode=="body6")))

    def test_q8_pair(self):
        args = SimpleNamespace(pack_copy=False, pack_mtp=False, dense_spec=False, pair_q8=True)
        for mode in ("base", "qrox", "singleton4", "gate6"):
            self.assertEqual(kernel_options(args, mode)["QROX_Q8_PAIR"], "0")
        args.with_body = True
        for mode in ("body", "dense", "singleton4", "gate6"):
            self.assertEqual(kernel_options(args, mode)["QROX_Q8_PAIR"], "1")

    def test_bf16(self):
        args = SimpleNamespace(pack_copy=False, pack_mtp=False, dense_spec=False, bf16=True)
        for mode in ("base", "qrox", "tiled4", "gate6-singleton"):
            self.assertEqual(kernel_options(args, mode)["QROX_BF16"], str(int(mode != "base")))
        args.bf16 = False
        self.assertEqual(kernel_options(args, "qrox")["QROX_BF16"], "0")

    def test_packed_body(self):
        args = SimpleNamespace(pack_copy=False, pack_mtp=False, dense_spec=False, with_body=True)
        for mode in ("base","qrox","all4","pack6"):
            env = kernel_options(args, mode)
            self.assertEqual(env["QROX_Q8"], env["QROX_PACK"])
            self.assertEqual(env["QROX_SKIP_LOGITS"], env["QROX_PACK"])

    def test_rss_and_text(self):
        def row(mode, rss, digest):
            return dict(long(mode, 12), critical_prompt_ms=11000, peak_rss_kib=rss,
                        timings=[dict(text_hash=digest)]*6)
        out = report([row("base", 2**20, "a"), row("pack6", 2**21, "b")])
        self.assertIn("exact_runs=0/1 rss_gib=2.000 delta_gib=+1.000", out)

    def test_approximate_text_match_count(self):
        def row(mode, last, k):
            return dict(long(mode, 12), critical_prompt_ms=10000, prompt_experts=k,
                        timings=[dict(text_hash=v) for v in "abcde" + last])
        out = report([row("base", "f", 8), row("qrox", "g", 4), row("qrox", "f", 4)])
        self.assertIn("prompt_experts=4", out)
        self.assertIn("exact_texts=11/12 exact_runs=1/2", out)
        self.assertIn("best=base", out)

    def test_matching_prefix(self):
        baseline = None
        for mode, ids, expected in [("qrox",[1,2],None), ("base",[1,2],2),
                                    ("replay",[1,3],1), ("base",[2,2],0)]:
            row = single(mode, 5)
            row["timings"][0]["_ids"] = ids
            baseline = record_prefix(row, baseline)
            self.assertNotIn("_ids", row["timings"][0])
            self.assertEqual(row.get("matching_prefix"), expected)
        self.assertEqual(record_prefix(long("base", 5), baseline), [1,2])

    def test_copy_replay(self):
        args = SimpleNamespace(pack_copy=False, pack_mtp=False, dense_spec=False)
        self.assertEqual(drafting("replay", 6), drafting("adaptive", 6))
        self.assertEqual(drafting("replay", 6)[1][1::2], ["6", "16"])
        for mode in ("base", "adaptive", "adaptive-mtp", "replay"):
            opts = kernel_options(args, mode)
            self.assertEqual(opts["QROX_COPY_REPLAY"], str(int(mode == "replay")))
            self.assertEqual(opts["QROX_ADAPT_COPY"], str(int(mode != "base")))

    def test_adaptive(self):
        args = SimpleNamespace(pack_copy=False, pack_mtp=False, dense_spec=False)
        for mode, fixed in [("adaptive7", "copy7"), ("adaptive", "copy16"), ("adaptive-mtp", "cascade")]:
            self.assertEqual(drafting(mode), drafting(fixed))
            self.assertEqual(kernel_options(args, mode)["QROX_ADAPT_COPY"], "1")
            self.assertEqual(kernel_options(args, fixed)["QROX_ADAPT_COPY"], "0")

    def test_cascade(self):
        spec, opts = drafting("cascade")
        self.assertEqual(spec, ["ngram-simple", "draft-mtp"])
        self.assertEqual(opts, drafting("copy8")[1] + drafting("mtp2")[1])
        self.assertEqual(drafting("base"), ([], []))

    def test_separate_winners(self):
        rows = [single("base",26.8),single("copy8",107.2),single("pack4",29),
                long("base",52.8),long("copy8",50),long("pack4",13.2)]
        summary = report(rows)
        self.assertIn("B=1 best=copy8",summary)
        self.assertIn("B=6 best=pack4",summary)
        self.assertEqual(summary.count("vs base 4.000x"),2)

    def test_reject_any_mismatch(self):
        rows = [single("base",26.8),single("copy8",150),single("copy8",155,"drift"),
                long("base",52.8),long("pack4",10),long("pack4",10,29)]
        summary = report(rows)
        self.assertEqual(summary.count("best=base"),2)
        self.assertNotIn("vs base 4.000x",summary)

    def test_unstable_baseline(self):
        summary = report([single("base",26),single("base",27,"drift"),single("copy8",40)])
        self.assertIn("No eligible mode 1",summary)

    def test_strict_fields(self):
        self.assertEqual(score('{"v":true}', {"v":1}),0)
        self.assertEqual(score('{"v":1}', {"v":1}),1)
        self.assertEqual(score('{"v":1} extra', {"v":1}),0)

    def test_probability_diagnostic(self):
        from workload import prompt_plan, prompt_bytes, compare_scores, greedy_scores
        data = dict(tokens=[1, 2], completion_probabilities=[
            dict(id=1, logprob=-0.1), dict(id=2, logprob=-0.2)])
        base = single("base", 10)
        base.update(matching_prefix=2)
        base["timings"][0]["_scores"] = greedy_scores(data)
        scores = compare_scores(base, None)
        self.assertNotIn("_scores", base["timings"][0])
        self.assertIsNone(base["first_score_shift"])
        candidate = single("adaptive", 5)
        candidate.update(matching_prefix=1)
        candidate["timings"][0]["_scores"] = [-0.15, -3.0]
        compare_scores(candidate, scores)
        self.assertEqual(candidate["first_score_shift"], 1)
        self.assertAlmostEqual(candidate["max_logprob_delta"], 0.05)
        data["tokens"].reverse()
        with self.assertRaises(RuntimeError):
            greedy_scores(data)


class CandidateModel(unittest.TestCase):
    def test_abba_uses_correct_model_and_never_ranks(self):
        import json
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            original, alternate = root / "original", root / "alternate"
            original.touch()
            alternate.touch()
            cases = root / "cases"
            cases.write_text(json.dumps({"single": "test"}))
            argv = ["workload.py", str(original), str(cases), "--candidate-model", str(alternate),
                    "--modes", "base", "qrox", "--runs", "2", "--single-only", "--out", str(root / "out")]
            seen = []

            def measure(args, mode, jobs, log):
                seen.append((mode, args.model))
                row = single(mode, 10)
                row["timings"][0]["_ids"] = [1, 2] if mode=="base" else [1, 3]
                return row

            out = io.StringIO()
            with patch("sys.argv", argv), patch.object(workload, "measure", measure), contextlib.redirect_stdout(out):
                workload.main()
            self.assertEqual(seen, [("base", original), ("qrox", alternate),
                                    ("qrox", alternate), ("base", original)])
            self.assertNotIn("best=", out.getvalue())
            rows = list(map(json.loads, (root / "out/results.jsonl").read_text().splitlines()))
            self.assertEqual([r["alternate_weights"] for r in rows], [False, True, True, False])
            self.assertEqual([r["matching_prefix"] for r in rows], [2, 1, 1, 2])
