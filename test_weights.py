import contextlib
import io
from pathlib import Path
import struct
import tempfile
import unittest

from weights import estimate, summarize


class Weights(unittest.TestCase):
    def test_decode_scope(self):
        data = [(b"blk.0.attn_qkv_gate.weight", (2048, 12288), 8),
                (b"blk.0.ffn_up_exps.weight", (2048, 512, 256), 12),
                (b"per_layer_token_embd.weight", (128, 160003584), 20),
                (b"blk.40.attn_q.weight", (2048, 8192), 8)]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "header.gguf"
            with path.open("wb") as f:
                f.write(struct.pack("<4sIQQ", b"GGUF", 3, len(data), 1))
                f.write(struct.pack("<Q3sIIQHH", 3, b"key", 9, 2, 2, 11, 12))
                for name, shape, kind in data:
                    f.write(struct.pack("<Q", len(name)) + name)
                    f.write(struct.pack(f"<I{len(shape)}QIQ", len(shape), *shape, kind, 0))
            totals, shapes = estimate([path])
            self.assertEqual(totals, {"Q8_0": 2048*12288*34//32, "Q4_K": 2048*512*8*144//256})
            self.assertEqual(shapes, {(2048,12288):1})
            with self.assertRaises(ValueError):
                estimate([path, path])

    def test_shape_weighting(self):
        shapes = {(2048,512):2, (2048,248320):1}
        lines = ["Q8 K=2048 rows=512 B=1 max_abs=0 base_us=200 packed_us=100",
                 "Q8 K=2048 rows=248320 B=1 max_abs=0 base_us=800 packed_us=600",
                 "Q8 K=2048 rows=512 B=128 max_abs=0 base_us=600 packed_us=100"]
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            summarize(shapes, lines)
        self.assertIn("measured=3/3 base=1.20 ms packed=0.80 ms ratio=1.500x", out.getvalue())
        self.assertIn("B=128 measured=2/2", out.getvalue())
        with self.assertRaises(ValueError):
            summarize(shapes, lines*2)

    def test_panel_comparison(self):
        shapes = {(2048,512):2, (2048,248320):1}
        lines = []
        for flag, us in [(0, 90), (1, 45), (1, 55), (0, 110)]:
            lines.append(f"Panel={flag}")
            for b in (17, 128):
                lines.append(f"Q8 K=2048 rows=512 B={b} max_abs=0 base_us=200 packed_us={us}")
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            summarize(shapes, lines)
        self.assertEqual(out.getvalue().count("off/on=2.000x base/off=2.000x base/on=4.000x"), 2)
        for partial in (lines[1:], lines[2:]):
            with self.assertRaises(ValueError):
                summarize(shapes, partial)
