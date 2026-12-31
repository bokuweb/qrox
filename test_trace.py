import contextlib
import io
import unittest

from trace import expert_placement, verify_graphs, qsa_profile, q8_reuse, prompt_costs, shared_routes, ffn_plan, io_profile, six_launch_us, ffn_changes, decode_graphs, prompt_graphs, report


def graph(width="1", us=8):
    return ["QROX_GRAPH_BEGIN", "QROX_OP ADD 385 3",
            f"QROX_OP Q8_QKV_GATE_B{width} 30 5",
            f"QROX_OP Q8_OUT_PROJ_B{width} 40 6",
            f"QROX_OP Q8_OUTPUT_B1 1 {us}", "QROX_GRAPH_END"]


class TraceTests(unittest.TestCase):
    def test_placement(self):
        def step(width="1", layout="16 64 0 40 0 0"):
            g = graph(width)
            g[1:1] = ["QROX_BANKS "+layout, "QROX_IO pageins bytes 3 1024"]
            g[-1:-1] = ["QROX_OP EXPERT_GATE_UP_q4_K 48 10",
                        "QROX_OP EXPERT_GATE_UP_q5_K 32 8", "QROX_OP EXPERT_DOWN_q6_K 40 6"]
            return g
        lines = step("7_PLUS") + step()
        out = expert_placement(lines, 1)
        self.assertEqual((out["gate_up_repacked"], out["down_mapped"]), (64, 40))
        self.assertEqual((out["gate_up_us"], out["down_us"], out["bytes"]), (18, 6, 1024))
        for bad in ("80 0 0 40 0 0", "16 64 0 39 0 0", "16 64 0 40 1 -1"):
            with self.assertRaises(ValueError):
                expert_placement(lines + step(layout=bad), 2)
        with self.assertRaises(ValueError):
            expert_placement([l for l in lines if not l.startswith("QROX_BANKS")], 1)

    def test_verify_graphs(self):
        target = graph("3")
        target[-2] = "QROX_OP Q8_OUTPUT_B3 1 18"
        result = verify_graphs(graph("3") + graph() + target)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0][-1], ("Q8_OUTPUT_B3", 1, 18))
        with self.assertRaises(ValueError):
            verify_graphs(graph("3") + graph())
        with self.assertRaises(ValueError):
            verify_graphs(target[:2] + target[3:])

    def test_qsa_profile(self):
        short = ["QROX_GRAPH_BEGIN", "QROX_OP MM_bf16_2048x128 10 70",
                 "QROX_OP TOP_K 10 8", "QROX_GRAPH_END"]
        rank = ["QROX_OP MM_bf16_2048x512 10 120", "QROX_OP LIGHTNING_INDEXER 10 60"]
        full = short[:-1] + rank + short[-1:]
        self.assertEqual(qsa_profile(short*2 + full), [
            [0, 1, "all", 140, 0, 0, 16], [2, 2, "ranked", 70, 120, 60, 8]])
        for lines in ([], short[:1]+short[2:], short[:-1]+rank[:1]+short[-1:], graph()):
            with self.assertRaises(ValueError):
                qsa_profile(lines)

    def test_q8_reuse(self):
        prefix = "QROX_REUSE_Q8 2048 512 32 "
        self.assertEqual(q8_reuse([prefix+"28", "other", prefix+"32"]), [(2048,512,2,1,64,60)])
        for rows in ([], [prefix+"1"], [prefix+"29"], [prefix+"33"]):
            with self.assertRaises(ValueError):
                q8_reuse(rows)

    def test_prompt_costs(self):
        prompt = graph("7_PLUS")
        with self.assertRaises(ValueError):
            list(prompt_costs(prompt))
        prompt[2:2] = ["QROX_OP EXPERT_DOWN_q5_K 40 30", "QROX_OP MM_bf16_2048x512 1 8"]
        rows = list(prompt_costs(graph()+prompt))
        self.assertEqual(rows[0], ("EXPERT", 30, .5, 60/45, 2))
        self.assertEqual(dict((k, us) for k, us, *_ in rows),
                         {"Q8": 19, "MM_bf16": 8, "other": 3, "EXPERT": 30})

    def test_shared_routes(self):
        event = ["QROX_SHARED 32 70 25 120"]
        prompt = graph("7_PLUS")
        self.assertEqual(shared_routes(graph()+event*39+prompt), [(1, 39, 1248, 2730, 975, 4680)])
        timed = prompt[:-1] + ["QROX_OP EXPERT_DOWN_q6_K 8 110", prompt[-1]]
        rows = shared_routes(timed + event*39 + timed + timed, timings=True)
        self.assertEqual(rows, [(1, 39, 1248, 2730, 975, 4680, 110, 19, 132)])
        history = ["QROX_HISTORY_WIDTH 8"] + event
        self.assertEqual(shared_routes(history*39+prompt), shared_routes(event*39+prompt))
        for bad in [history*38+event+prompt, (["QROX_HISTORY_WIDTH 7"]+event)*39+prompt,
                    history*39+prompt+["QROX_HISTORY_WIDTH 8"], event*78+prompt, event*39+graph(), prompt+event, prompt,
                    ["QROX_SHARED 32 5 6 192"]*39+prompt]:
            with self.assertRaises(ValueError):
                shared_routes(bad)

    def test_io_profile(self):
        mac = graph("7_PLUS")
        mac.insert(1, "QROX_IO pageins bytes 3 8192")
        linux = graph()
        linux.insert(1, "QROX_IO majflt inblock 1 2")
        self.assertEqual(io_profile(iter(mac)), (("pageins", "bytes"), [(0, "B7+", 22, 3, 8192, 0, 0)]))
        self.assertEqual(io_profile(linux * 2)[1][-1], (1, "other", 22, 1, 2, 0, 0))
        reduced = [s.replace(" 30 5", " 28 5").replace(" 40 6"," 36 6") for s in mac]
        self.assertEqual(io_profile(reduced, "27,30,32,35")[1][0][1], "B7+")
        compressed = [s.replace("Q8_QKV_GATE_B7_PLUS", "MM_q4_0_2048x12288")
                      .replace(" 36 6", " 8 6") for s in reduced]
        compressed.insert(-1, "QROX_OP MM_q4_0_4096x2048 28 3")
        self.assertEqual(io_profile(compressed, "27,30,32,35")[1][0][1], "B7+")
        for wrong in ("", "1,2", "27,28,29,30", "1,1", "0", "39"):
            with self.assertRaises(ValueError):
                io_profile(reduced, wrong)
        advised = mac[:1] + ["QROX_READAHEAD 119 3"] + mac[1:]
        self.assertEqual(io_profile(advised + mac)[1][0][-2:], (119, 3))
        for bad in ([], graph(), mac + linux, mac[:1] + ["QROX_READAHEAD 1 2"] + mac[1:], mac[:-1], mac + [mac[1]], mac[:2] + mac[1:],
                    mac[:1] + ["QROX_IO pageins bytes -1 0"] + mac[2:]):
            with self.assertRaises(ValueError):
                io_profile(bad)

    def test_six_launch(self):
        lines = [f"{stamp} I slot launch_slot_: id  {i} | task 0 | processing task, is_child = 0"
                 for i, stamp in enumerate(["0.59.999.990"] + [f"1.00.000.00{i}" for i in range(5)])]
        self.assertEqual(six_launch_us(lines[::-1]), [0, 10, 11, 12, 13, 14])
        for invalid in (lines[1:], lines + lines):
            with self.assertRaises(ValueError):
                six_launch_us(invalid)

    def test_ffn_plan(self):
        lines = [f"QROX_FFN_CHANGE {i} 32 {39-i} 4" for i in range(39)]
        self.assertEqual(ffn_plan(lines), "6"*9 + "4"*30 + "8")
        self.assertEqual(ffn_plan(reversed(lines), True), "6"*9 + "4"*14 + "2"*16 + "8")
        for bad in (lines[:-1], [line.replace(" 32 ", " 0 ") for line in lines]):
            with self.assertRaises(ValueError):
                ffn_plan(bad)

    def test_block_energy(self):
        lines = [f"QROX_BLOCK_CHANGE {i} 32 {39-i} 4" for i in range(39)]
        self.assertEqual(ffn_changes(lines + ["QROX_FFN_CHANGE 38 1 3 4"], True)[0], (.5, 38, 32))
        with self.assertRaises(ValueError):
            ffn_changes(lines[1:], True)
        with self.assertRaises(ValueError):
            ffn_changes(lines)

    def test_ffn_energy(self):
        lines = [f"QROX_FFN_CHANGE {i} 32 {39-i} 4" for i in range(39)]
        more = [f"QROX_FFN_CHANGE {i} 64 3 12" for i in range(39)]
        self.assertEqual(ffn_changes(lines + more)[0], (.5, 38, 96))
        for invalid in ([], lines[:-1], lines + more[:-1], lines + [s.replace(" 12", " nan") for s in more]):
            with self.assertRaises(ValueError):
                ffn_changes(invalid)

    def test_excludes_warmup_and_prompt(self):
        lines = graph("2_6") + graph("7_PLUS") + graph() + graph(us=10)
        for data in (lines, [s for s in lines if s.startswith("QROX_OP")]):
            steps = decode_graphs(data, 2)
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                report(steps, True)
            self.assertIn("Q8_OUTPUT_B1 2 0.02 9.0 39.13 9.0 10", out.getvalue())

    def test_wide_batches(self):
        lines = graph("7") + graph("8") + graph("9_PLUS") + graph("7_PLUS")
        self.assertEqual(len(prompt_graphs(lines)), 4)
        mixed = graph("7")
        mixed.insert(2, "QROX_OP Q8_QKV_GATE_B8 1 1")
        with self.assertRaisesRegex(ValueError, "Mixed"):
            prompt_graphs(mixed)

    def test_mixed_prompt_batches(self):
        lines = graph("2") + graph("7_PLUS") + graph("6") + graph("7_PLUS") + graph()
        self.assertEqual(len(prompt_graphs(lines)), 2)
        with self.assertRaises(ValueError):
            prompt_graphs(graph("6"))
        with self.assertRaises(ValueError):
            prompt_graphs(graph("7_PLUS")[:-1])

    def test_reject_partial_trace(self):
        for invalid in (graph()[:-1], graph()[1:], graph("2_6"), graph()+graph(),
                        [s for s in graph() if "OUTPUT" not in s]):
            with self.assertRaises(ValueError):
                decode_graphs(graph("7_PLUS")+invalid, 1)

    def test_selective_linear_projection_width(self):
        for kind in ("q4_0", "q5_0"):
            def converted(width, n=30):
                lines = graph(width)
                lines[2] = f"QROX_OP MM_{kind}_2048x12288 {n} 5"
                lines[3] = f"QROX_OP Q8_OUT_PROJ_B{width} 10 2"
                lines.insert(4, f"QROX_OP MM_{kind}_4096x2048 30 4")
                return lines
            lines = converted("7_PLUS") + converted("1")
            self.assertEqual(len(prompt_graphs(lines)), 1)
            self.assertIn((f"MM_{kind}_4096x2048", 30, 4), decode_graphs(lines, 1)[0])
            for bad in (converted("2"), converted("1", 29), converted("1", 31)):
                with self.assertRaises(ValueError):
                    decode_graphs(converted("7_PLUS") + bad, 1)
