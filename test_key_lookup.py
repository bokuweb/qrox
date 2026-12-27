import unittest

from key_lookup import lookup
from smoke_cases import document


class LookupTests(unittest.TestCase):
    def test_exact_id_and_suffix(self):
        text = "Find A-10 now\n<data>A-1 apple\nA-10 orange\nA-101 pear</data>\nJSON"
        self.assertEqual(lookup(text, "<data>", "</data>"),
                         "Find A-10 now\n<data>A-10 orange</data>\nJSON")

    def test_ambiguous_or_missing_preserves_input(self):
        for text in ["A B<A 1\nB 2>", "A<A 1\nA 2>", "C<A 1\nB 2>",
                     "A<A 1\nnotes>", "A<A 1\nB 2", "A<B 2><A 1>", "A>A 1<",
                     "A-10<A-1 apple\n10 orange>", "A<A 1\n\nB 2>"]:
            with self.subTest(text=text):
                self.assertEqual(lookup(text, "<", ">"), text)

    def test_query_alone_selects_row(self):
        d = document(0)
        modified = d["prompt"].replace("JP-1702", "JP-1709", 1)
        result = lookup(modified, **d["lookup"])
        self.assertEqual(result.count("JP-1709"), 2)
        self.assertNotIn("JP-1702", result)
        self.assertTrue(result.endswith("<think></think>"))

    def test_workload_repeats_lookup_only_when_enabled(self):
        import contextlib
        import io
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        import workload

        docs = [document(i) for i in range(6)]
        with TemporaryDirectory() as tmp:
            cases = Path(tmp) / "cases.json"
            cases.write_text(json.dumps(dict(docs=docs)))
            for enabled in (False, True):
                out = Path(tmp) / str(enabled)
                argv = ["workload.py", str(cases), str(cases), "--modes", "qrox",
                        "--six-only", "--runs", "2", "--out", str(out)]
                if enabled:
                    argv.append("--key-lookup")
                def measure(args, mode, jobs, log):
                    for job, doc in zip(jobs, docs):
                        self.assertEqual(job["prompt"].count("配送先 "), 1 if enabled else 18)
                        self.assertEqual(job["expected"], doc["expected"])
                    return dict(mode=mode, parallel=6, correct=30, seconds=1, output_tokens=24)
                with patch("sys.argv", argv), patch.object(workload, "measure", measure), \
                        patch("key_lookup.lookup", wraps=lookup) as find, contextlib.redirect_stdout(io.StringIO()):
                    workload.main()
                self.assertEqual(find.call_count, 12 if enabled else 0)
                rows = (out / "results.jsonl").read_text().splitlines()
                self.assertEqual(len(rows), 2)
                for row in map(json.loads, rows):
                    self.assertEqual(row.get("retrieved_docs"), 6 if enabled else None)
                    self.assertEqual(row["seconds"], 1 + row.get("lookup_seconds", 0))

    def test_draft_from_input_only(self):
        from key_lookup import draft_record
        schema = dict(record=r"(?P<key>\S+) (?P<count>\d+)", response='{"$key":$count}')
        bounds = dict(start="<", stop=">")
        for prompt in ["A<A 7>", "A<B 1\nA 7>"]:
            self.assertEqual(draft_record(prompt, bounds, schema), '{"A":7}')
        for prompt in ["A<A invalid>", "A<A 1\nA 2>", "B<A 1>"]:
            self.assertEqual(draft_record(prompt, bounds, schema), "")

    def test_ledger_schema(self):
        import json
        from pathlib import Path
        from key_lookup import draft_record
        from workload import drafting
        schema = json.loads(Path(__file__).with_name("ledger-hint.json").read_text())
        for i in range(6):
            d = document(i)
            for prompt in (d["prompt"], lookup(d["prompt"], **d["lookup"])):
                candidate = draft_record(prompt, d["lookup"], schema)
                self.assertEqual(json.loads(candidate), d["expected"])
        for size in ("16", "48"):
            methods, options = drafting("hint"+size)
            self.assertEqual(methods, ["ngram-simple"])
            self.assertEqual(options[-1], size)
