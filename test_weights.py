import contextlib
import io
from pathlib import Path
import struct
import tempfile
import unittest

from weights import estimate, summarize
from q8_storage import ranges


class Weights(unittest.TestCase):
    def test_payload_alignment(self):
        key = b"general.alignment"
        name = b"output.weight"
        header = struct.pack("<4sIQQ", b"GGUF", 3, 1, 1)
        header += struct.pack("<Q", len(key)) + key + struct.pack("<II", 4, 256)
        header += struct.pack("<Q", len(name)) + name + struct.pack("<IQQIQ", 2, 32, 2, 8, 256)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "payload.gguf"
            path.write_bytes(header.ljust(512 + 68, b"\0"))
            self.assertEqual(list(ranges(path)), [(512, 2)])
            path.write_bytes(path.read_bytes()[:-1])
            with self.assertRaises(ValueError):
                list(ranges(path))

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

    def test_dual_decode_includes_logits(self):
        shapes = {(2048,512):2, (2048,248320):1}
        lines = []
        for flag in (0,1,1,0):
            lines.append(f"Dual={flag}")
            lines.append("Q8 K=2048 rows=512 B=1 max_abs=0 base_us=200 packed_us=100")
            lines.append(f"Q8 K=2048 rows=248320 B=1 max_abs=0 base_us=400 packed_us={200-100*flag}")
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            summarize(shapes, lines)
        self.assertIn("off/on=1.333x", out.getvalue())
        with self.assertRaises(ValueError):
            summarize(shapes, lines[:-1])

    def test_decode_stream(self):
        shapes = {(2048,512):1}
        lines = []
        for flag in ("0","small","small","0"):
            lines.append(f"Dual={flag}")
            lines.append("Q8 K=2048 rows=512 B=1 max_abs=0 base_us=200 packed_us=100")
            lines.append("Stream B=1 matrices=413 bytes=2401189888 runs=12 base_ms=90 "
                         f"packed_ms={60 if flag == 'small' else 80} 1.0x")
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            summarize(shapes, lines)
        self.assertIn("Stream Dual=small base=90.000 ms off=80.000 ms on=60.000 ms", out.getvalue())
        with self.assertRaises(ValueError):
            summarize(shapes, lines[:-1])

    def test_four_blocks_stream(self):
        lines = []
        for flag in (0,1,1,0):
            lines.append(f"QROX_Q8_FOUR={flag}")
            lines.append("Q8 K=2048 rows=248320 B=1 max_abs=0 base_us=200 packed_us=100")
            lines.append(f"Stream B=1 matrices=413 bytes=2401189888 base_ms=90 packed_ms={80-flag*16}")
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            summarize({(2048,248320):1}, lines)
        self.assertIn("Stream QROX_Q8_FOUR=1 base=90.000 ms off=80.000 ms on=64.000 ms", out.getvalue())
        with self.assertRaises(ValueError):
            summarize({(2048,248320):1}, lines[:-1])


class Requant(unittest.TestCase):
    def test_rewrite_offsets_and_untouched_payload(self):
        from requant_dense import rewrite
        from weights import tensor_index
        names = [b"blk.0.attn_q.weight", b"blk.40.attn_q.weight", b"output.weight"]
        header = struct.pack("<4sIQQ", b"GGUF", 3, 3, 0)
        for i, name in enumerate(names):
            header += struct.pack("<Q", len(name)) + name + struct.pack("<IQQIQ", 2, 32, 2, 8, 96*i)
        data = header.ljust((len(header)+31)//32*32, b"\0")
        data += b"".join((bytes([i])*68).ljust(96, b"\0") for i in range(1,4))
        for target, size in [(2, 36), (6, 44)]:
            dst = io.BytesIO()
            self.assertEqual(rewrite(io.BytesIO(data), dst, target, lambda b: b[:size]),
                             (2, (68-size)*2))
            dst.seek(0)
            base, entries = tensor_index(dst)
            self.assertEqual(entries, [(n.decode(), (32, 2), t, off)
                for n,t,off in zip(names,[target,8,target],[0,64,160])])
            for i, (_,_,_,off) in enumerate(entries,1):
                dst.seek(base+off)
                length = 68 if i==2 else size
                self.assertEqual(dst.read(length), bytes([i])*length)
            with self.assertRaises(ValueError):
                rewrite(io.BytesIO(data[:-40]), io.BytesIO(), target, lambda b: b[:size])

    def test_q6_k_superblocks(self):
        from requant_dense import rewrite
        from weights import tensor_index

        def source(width):
            name = b"blk.0.attn_q.weight"
            header = struct.pack("<4sIQQQ", b"GGUF", 3, 1, 0, len(name)) + name
            header += struct.pack("<IQQIQ", 2, width, 512 // width, 8, 0)
            return io.BytesIO(header.ljust((len(header)+31)//32*32, b"\0") + bytes(16*34))

        dst = io.BytesIO()
        self.assertEqual(rewrite(source(256), dst, 14, lambda b: b[:420]), (1, 124))
        dst.seek(0)
        base, entries = tensor_index(dst)
        self.assertEqual(entries, [("blk.0.attn_q.weight", (256, 2), 14, 0)])
        self.assertEqual(len(dst.getvalue()) - base, 448)
        with self.assertRaisesRegex(ValueError, "Row incompatible"):
            rewrite(source(128), io.BytesIO(), 14, lambda b: b[:420])
        with self.assertRaisesRegex(ValueError, "encoded size"):
            rewrite(source(256), io.BytesIO(), 14, lambda b: b[:210])

    def test_selective_conversion(self):
        from requant_dense import rewrite
        from weights import tensor_index
        names = ["blk.0.attn_qkv_gate.weight", "blk.0.ssm_out.weight", "blk.3.attn_output.weight",
                 "output.weight", "blk.40.attn_qkv_gate.weight", "token_embd.weight"]
        header = struct.pack("<4sIQQ", b"GGUF", 3, len(names), 0)
        for i, name in enumerate(names):
            header += struct.pack("<Q", len(name)) + name.encode() + struct.pack("<IQQIQ", 2, 32, 2, 8, 96*i)
        data = header.ljust((len(header)+31)//32*32, b"\0")
        data += b"".join((bytes([i])*68).ljust(96, b"\0") for i in range(len(names)))
        for scope, indices in (("head", [3]), ("qkv", [0]), ("linear", [0,1]),
                               ("body", [0,1,2]), ("all", [0,1,2,3])):
            dst = io.BytesIO()
            self.assertEqual(rewrite(io.BytesIO(data), dst, 2, lambda b: b[:36], scope),
                             (len(indices), 32*len(indices)))
            dst.seek(0)
            base, entries = tensor_index(dst)
            for i, (name, _, kind, off) in enumerate(entries):
                self.assertEqual(name, names[i])
                self.assertEqual(kind, 2 if i in indices else 8)
                dst.seek(base+off)
                length = 36 if kind == 2 else 68
                self.assertEqual(dst.read(length), bytes([i])*length)
