import unittest
from pathlib import Path

from routes import counts, extract, validate


class RouteTest(unittest.TestCase):
    def test_fixture(self):
        raw = Path(__file__).with_name("profiles").joinpath("m1-qwen4/ledger.routes").read_bytes()
        validate(raw)
        for tokens in (128, 512):
            hits = counts(raw, range(39), tokens)
            self.assertEqual(sum(hits), 39*8*tokens)
            self.assertLessEqual(max(hits), tokens)
        self.assertEqual(max(hits), 491)

    def test_capture(self):
        layer = bytes(range(8))*512
        record = b"promptQROX_CAPTURE " + layer.hex().encode() + b"\r\n"
        raw = extract(record*39)
        self.assertEqual(raw, layer*39)
        validate(raw)
        for bad in (extract(record*38), raw+b"x", bytes(len(raw))):
            with self.assertRaises(ValueError):
                validate(bad)
