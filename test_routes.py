import unittest
from pathlib import Path

from routes import counts, extract, team_load, tiled_load, validate


class RouteTest(unittest.TestCase):
    def test_tiled_load(self):
        layer = bytes([9]*31 + [1]*32 + [7]*33)
        for n in (1, 2, 7, 16, 32):
            for rows in (512, 2048):
                strip, loads = tiled_load(layer, rows, n, True)
                self.assertEqual(sum(loads), 5*rows//16)
                self.assertGreaterEqual(2*rows//strip, n)
        self.assertEqual(tiled_load(layer, 512, 32, True), (32, [4]*16 + [6]*16))

    def test_teams(self):
        layer = bytes([0]*31 + [1]*32 + [2]*33 + [3]*49 + [4]*64 + [5]*129)
        self.assertEqual(team_load(layer, 512), (64, [36]*8+[16]*16+[20]*8))
        raw = Path(__file__).with_name("profiles").joinpath("m1-qwen4/ledger.routes").read_bytes()
        for rows in (512, 2048):
            for i in range(0, len(raw), 4096):
                layer = raw[i:i+4096]
                strip, loads = team_load(layer, rows)
                self.assertEqual(len(loads), 32)
                self.assertEqual(sum(loads), sum(tiled_load(layer, rows, 32, True)[1]))

    def test_tile_minimum(self):
        layer = bytes([0]*15 + [1]*16 + [2]*17 + [3]*31 + [4]*32)
        for n in (2, 7, 32):
            for minimum, tiles in ((16, 7), (32, 2)):
                strip, loads = tiled_load(layer, 512, n, True, minimum)
                self.assertEqual(sum(loads), 32*tiles)

    def test_fixture(self):
        raw = Path(__file__).with_name("profiles").joinpath("m1-qwen4/ledger.routes").read_bytes()
        validate(raw)
        for tokens in (128, 512):
            hits = counts(raw, range(39), tokens)
            self.assertEqual(sum(hits), 39*8*tokens)
            self.assertLessEqual(max(hits), tokens)
        self.assertEqual(max(hits), 491)

    def test_ownership(self):
        from routes import ownership
        layer = bytes(range(8))*512
        for rows in (512, 2048):
            vectors = 512 if rows == 512 else 4096
            total = len(layer) * (rows // 16)
            self.assertEqual(ownership(layer, rows, 1), ([total], vectors))
            self.assertEqual(ownership(layer, rows, 32), ([total//32]*32, 4*4096))
            loads, _ = ownership(layer, rows, 7)
            self.assertEqual(sum(loads), total)
            self.assertLessEqual(max(loads)-min(loads), 512)

    def test_capture(self):
        layer = bytes(range(8))*512
        record = b"promptQROX_CAPTURE " + layer.hex().encode() + b"\r\n"
        raw = extract(record*39)
        self.assertEqual(raw, layer*39)
        validate(raw)
        for bad in (extract(record*38), raw+b"x", bytes(len(raw))):
            with self.assertRaises(ValueError):
                validate(bad)


class DecodeRouteTest(unittest.TestCase):
    def test_cost(self):
        from decode_routes import steps, traffic
        first = bytes(range(8))*40
        second = bytes(range(4, 12))*40
        trace = steps(first+second)
        self.assertEqual(traffic(trace, 1, 100, [2]*40), 740)
        self.assertEqual(traffic(trace, 2, 100, [2]*40), 530)
        for bad in (b"", first[:-1], bytes(320)):
            with self.assertRaises(ValueError):
                steps(bad)

    def test_oracle_prefers_repeated_expert(self):
        from decode_routes import oracle_costs
        trace = [[{1}], [{2}], [{2}]]
        # The cheaper split is [1], [2,2]. Only the latter pays a draft fee.
        self.assertEqual(oracle_costs(trace, 2, 100, [10], 5), {2: 225, 3: 330})
        self.assertEqual(oracle_costs(trace, 3, 100, [10], 5)[1], 130)
        self.assertEqual(oracle_costs(trace, 1, 100, [10]), {3: 330})
        from decode_routes import survey_widths
        self.assertEqual(survey_widths([[2, 1], [0]], 2), [2, 1, 1])
        limits = survey_widths([[2, 1], [0]], 1)
        self.assertEqual(oracle_costs(trace, 3, 100, [10], limits=limits), {3: 330})
        with self.assertRaises(ValueError):
            oracle_costs(trace, 3, 100, [10], limits=[1])
        for rows, width in (([], 1), (trace, 0), ([[{1}, {2}]], 1)):
            with self.assertRaises(ValueError):
                oracle_costs(rows, width, 100, [10])

    def test_decode_capture(self):
        from decode_routes import extract, steps
        raw = Path(__file__).with_name("profiles").joinpath("m1-qwen4/single.routes").read_bytes()
        self.assertEqual(len(steps(raw)), 127)
        record = b"prefixQROX_STEP 0001020304050607\n"
        log = record*41 + b"".join(b"QROX_STEP "+raw[i:i+8].hex().encode()+b"\n"
                                    for i in range(0, len(raw), 8))
        self.assertEqual(extract(log), raw)
        with self.assertRaises(ValueError):
            extract(log+record)
