import contextlib
import io
import unittest

from trace import ffn_changes, decode_graphs, prompt_graphs, report


def graph(width="1", us=8):
    return ["QROX_GRAPH_BEGIN", "QROX_OP ADD 385 3",
            f"QROX_OP Q8_QKV_GATE_B{width} 30 5",
            f"QROX_OP Q8_OUT_PROJ_B{width} 40 6",
            f"QROX_OP Q8_OUTPUT_B1 1 {us}", "QROX_GRAPH_END"]


class TraceTests(unittest.TestCase):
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
