import json
import unittest
from pathlib import Path

from fused_six import epyc_env, packing_counts, prepare, summarize
from smoke_cases import document


class FusedSix(unittest.TestCase):
    def setUp(self):
        self.docs = [document(i) for i in range(6)]
        self.schema = json.loads(Path("ledger-hint.json").read_text())

    def test_no_labels_in_requests(self):
        requests = prepare(self.docs, self.schema, False)
        self.assertEqual([r["prompt"] for r in requests], [d["prompt"] for d in self.docs])
        for d in self.docs:
            del d["expected"]
        self.assertEqual(requests, prepare(self.docs, self.schema, False))
        self.assertTrue(all(set(r) == {"prompt", "draft"} for r in requests))

    def test_retrieval_does_not_change_draft(self):
        full = prepare(self.docs, self.schema, False)
        short = prepare(self.docs, self.schema, True)
        for a, b in zip(full, short):
            self.assertLess(len(b["prompt"]), len(a["prompt"]))
            self.assertEqual(a["draft"], b["draft"])
        self.assertEqual(summarize({"answers": [r["draft"] for r in full]}, self.docs)["correct"], 30)

    def test_epyc_packing(self):
        common = b"QROX_PACKED_Q8 a\nQROX_PACKED_Q6 b\nQROX_PACKED_Q5 c\n"
        four = common + b"QROX_PACKED_Q4 d\nQROX_PACKED_IQ4 e\n"
        for mode, trace, wrong in (("registers4", four, common), ("registers6", common, four)):
            env = epyc_env(mode, True, False)
            self.assertEqual(env["QROX_Q8_PREFILL_DUAL"], "registers")
            for key in ("QROX_Q8_L2", "QROX_Q8", "QROX_PACK", "QROX_Q6", "QROX_FUSED_PACK", "QROX_PLE_CACHE"):
                self.assertEqual(env[key], "1")
            self.assertEqual(env["QROX_HISTORY_MASS"], "0")
            self.assertEqual(epyc_env(mode, False, True)["QROX_HISTORY_MASS"], "50")
            self.assertEqual(packing_counts(trace, mode)["Q6"], 1)
            with self.assertRaises(RuntimeError):
                packing_counts(wrong, mode)
            with self.assertRaises(RuntimeError):
                packing_counts(trace.replace(b"QROX_PACKED_Q8", b"missing"), mode)

    def test_no_record(self):
        del self.docs[1]["lookup"]
        job = prepare(self.docs, self.schema, True)[1]
        self.assertEqual(job, {"prompt": self.docs[1]["prompt"], "draft": ""})
