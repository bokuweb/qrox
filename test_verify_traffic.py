import unittest

from verify_traffic import expert_traffic


class ExpertTrafficTest(unittest.TestCase):
    def test_prompt_excluded_and_rejected_rows_included(self):
        sizes = list(range(1, 41))
        lines = ["QROX_VERIFY_ROUTE 39 1 8", "QROX_MTP_STEP 0 1 0.9"]
        lines += [f"QROX_VERIFY_ROUTE {i} 2 {8+i%9}" for i in range(40)]
        lines += ["QROX_MTP_ACCEPT 0 0", "QROX_MTP_SKIP 0"]
        lines += [f"QROX_VERIFY_ROUTE {i} 1 8" for i in range(40)]
        samples = [([0.9], 0), ([], 0)]
        self.assertEqual(expert_traffic(lines, samples, sizes),
                         (sum((16+i%9)*s for i, s in enumerate(sizes)), 24*sum(sizes)))
        for bad in ("", "QROX_VERIFY_ROUTE 38 1 8", "QROX_VERIFY_ROUTE 39 1 9",
                    "QROX_VERIFY_ROUTE 39 2 8", "QROX_MTP_SKIP 1"):
            with self.assertRaises(ValueError):
                expert_traffic(lines[:-1]+[bad], samples, sizes)

    def test_target_io_excludes_prompt_and_draft(self):
        from verify_traffic import target_io

        def graph(width, count, calls):
            return ["QROX_GRAPH_BEGIN", f"QROX_READAHEAD {calls} 0",
                    "QROX_IO pageins bytes 2 32768",
                    f"QROX_OP Q8_QKV_GATE_B{width} {count} 15",
                    "QROX_OP EXPERT_DOWN_q5_K 32 12", "QROX_GRAPH_END"]

        lines = graph(2, 30, 15) + ["QROX_MTP_STEP 0 1 0.99"] + graph(1, 1, 8)
        lines += [f"QROX_VERIFY_ROUTE {i} 2 12" for i in range(40)] + graph(2, 30, 480)
        lines += ["QROX_MTP_DROP 0 1 0.3"]
        lines += [f"QROX_VERIFY_ROUTE {i} 1 8" for i in range(40)] + graph(1, 30, 320)
        samples = [([0.99], 1), ([], 0)]
        self.assertEqual(target_io(lines, samples), dict(
            pageins=4, bytes=65536, advised=800, failed=0, active=800, expert_us=24, target_us=54))
        for bad, rounds in [(lines, samples[:1]), (lines, [([], 0), ([], 0)]),
                            (lines[:-1], samples), (lines + ["QROX_VERIFY_ROUTE 0 1 8"], samples)]:
            with self.assertRaises(ValueError):
                target_io(bad, rounds)

    def test_exact_wide_target_width(self):
        from verify_traffic import target_io

        def measure(label, width):
            lines = [f"QROX_VERIFY_ROUTE {i} {width} 8" for i in range(40)]
            lines += ["QROX_GRAPH_BEGIN", "QROX_IO majflt inblock 1 40",
                      f"QROX_OP Q8_QKV_GATE_B{label} 30 5", "QROX_GRAPH_END"]
            return target_io(lines, [([0.9] * (width - 1), 0)], ordinary=True)

        for width in (7, 8, 9, 12):
            label = width if width <= 8 else "9_PLUS"
            self.assertEqual(measure(label, width), measure("7_PLUS", width))
        with self.assertRaisesRegex(ValueError, "Unexpected target graph width"):
            measure(7, 8)

    def test_ordinary_decode_tail(self):
        from verify_traffic import decode_tail, target_io

        def graph(width):
            return ["QROX_GRAPH_BEGIN", "QROX_IO majflt inblock 1 40", "QROX_OP ADD 1 1",
                    f"QROX_OP Q8_QKV_GATE_B{width} 30 5", f"QROX_OP Q8_OUT_PROJ_B{width} 40 6",
                    "QROX_OP Q8_OUTPUT_B1 1 2", "QROX_GRAPH_END"]

        step = [f"QROX_VERIFY_ROUTE {i} 1 8" for i in range(40)] + graph("1")
        lines = graph("7_PLUS") + step * 2
        tail = decode_tail(lines, 3)
        self.assertEqual(tail, step * 2)
        self.assertEqual(target_io(tail, [([], 0)] * 2, ordinary=True)["inblock"], 80)
        with self.assertRaises(ValueError):
            decode_tail(lines, 2)
        with self.assertRaises(ValueError):
            decode_tail(["QROX_MTP_SKIP 0"] + lines, 3)
