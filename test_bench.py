import json
import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import bench


class BatchActivation(unittest.TestCase):
    def measure(self, variant, logs, strict=True, packed=None, widths="1", parallel=(7, 8)):
        config = SimpleNamespace(model="mock", prompt=32, generate=8, parallel=parallel,
                                 require_qwen_q8=strict, require_packed_batch=packed is not None)
        rows = [json.dumps(dict(n_kv_max=4096, pl=b, pp=32, tg=8, n_threads=4, n_gpu_layers=0))
                for b in config.parallel]
        result = SimpleNamespace(returncode=0, stdout="\n".join(rows + [f"qrox: Rust packed Q8 active ({b} columns)" for b in packed or []] + [
            f"qrox: Rust Qwen Q8 dense active ({b} columns) width={k}" for b, k in logs]))
        with patch.dict(os.environ, {"QROX_Q8_PACKED_BATCH": widths, "QROX_Q8_SEVEN": "1", "QROX_Q8_EIGHT": "1"}, clear=True), \
                patch.object(bench.subprocess, "run", return_value=result):
            return bench.measure(variant, config, 4)

    def test_separate_shapes(self):
        logs = [(7, 4096), (8, 2048), (7, 2048), (7, 2048)]
        rows = self.measure("qrox", logs, strict=False)
        self.assertEqual([r["qwen_q8_observed_widths"] for r in rows], [[2048, 4096], [2048]])
        with self.assertRaisesRegex(RuntimeError, "QROX_Q8_EIGHT"):
            self.measure("qrox", logs)
        self.assertTrue(all(r["qwen_q8_requested"] for r in self.measure("qrox", logs + [(8, 4096)])))

    def test_packed_activation(self):
        with self.assertRaisesRegex(RuntimeError, "8 columns"):
            self.measure("qrox", [], False, [7, 7])
        rows = self.measure("qrox", [], False, [8, 7])
        self.assertTrue(all(r["packed_batch_observed"] for r in rows))
        self.assertFalse(any(r["packed_batch_observed"] for r in self.measure("base", [], False, [])))

    def test_packed_subset(self):
        rows = self.measure("qrox", [], False, [2, 5], "25", [1, 2, 4, 5])
        for key in ("packed_batch_requested", "packed_batch_observed"):
            self.assertEqual([r[key] for r in rows], [False, True, False, True])
        with self.assertRaisesRegex(RuntimeError, "5 columns"):
            self.measure("qrox", [], False, [2], "25", [2, 4, 5])
        for invalid in ("", "0", "29", "2,4", "12"):
            with patch.dict(os.environ, {"QROX_Q8_PACKED_BATCH": invalid}):
                self.assertEqual(bench.packed_widths(), set())

    def test_baseline_never_requires_qrox(self):
        self.assertFalse(any(r["qwen_q8_requested"] for r in self.measure("base", [])))
