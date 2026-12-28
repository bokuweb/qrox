import json
import unittest
from pathlib import Path

from fused_six import prepare, summarize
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

    def test_no_record(self):
        del self.docs[1]["lookup"]
        job = prepare(self.docs, self.schema, True)[1]
        self.assertEqual(job, {"prompt": self.docs[1]["prompt"], "draft": ""})
