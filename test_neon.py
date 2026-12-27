"""Check the optional arm64 verifier against the compiled ggml single-column dot."""
import ctypes as ct
import platform
import random
import struct
import unittest
from pathlib import Path


@unittest.skipUnless(platform.machine() == "arm64", "Apple Silicon only")
class NeonVerify(unittest.TestCase):
    def test_columns(self):
        path = Path("build/qrox/bin/libggml-cpu.dylib")
        if not path.exists():
            self.skipTest("build qrox first")
        lib = ct.CDLL(str(path.resolve()))
        lib.qrox_neon_verify.restype = None
        lib.ggml_vec_dot_q8_0_q8_0.restype = None
        rng = random.Random(123)
        for n in (64, 256, 2048, 8192):
            def row():
                return b"".join(struct.pack("<e", rng.uniform(-1, 1)) + rng.randbytes(32)
                                for _ in range(n // 32))
            for cols in range(2, 6):
                x = row()
                ys = [row() for _ in range(cols)]
                stride = 7
                out = (ct.c_float * (stride * cols))()
                expected = type(out)()
                lib.qrox_neon_verify(n, out, ct.c_size_t(stride), x, b"".join(ys),
                                     ct.c_size_t(len(x)), cols)
                for i, y in enumerate(ys):
                    lib.ggml_vec_dot_q8_0_q8_0(n, ct.byref(expected, i * stride * 4),
                                               ct.c_size_t(0), x, ct.c_size_t(0),
                                               y, ct.c_size_t(0), 1)
                self.assertEqual(bytes(out), bytes(expected), (n, cols))
