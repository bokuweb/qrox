import unittest

from capture_six import extract, passes, verification_bytes


class SixCapture(unittest.TestCase):
    def test_shared_and_disjoint(self):
        rows = bytes(range(8))*5 + bytes(range(1, 9))
        lines = [b"ignored", b"QROX_SIX "+rows.hex().encode()+b"\n"]
        self.assertEqual(extract(lines), rows)
        self.assertEqual(passes(rows), ({5: 1, 6: 7, 1: 1}, [17, 9]))
        self.assertEqual(passes(bytes(range(48))), ({1: 48}, [48, 48]))

    def test_reject_invalid(self):
        for sample in (bytes(48), bytes(range(47)), b""):
            with self.assertRaises(ValueError):
                passes(sample)
        for lines in ([], [b"QROX_SIX a2"]):
            with self.assertRaises(ValueError):
                extract(lines)

    def test_eight_position_capture(self):
        shared = bytes(range(8))*8
        distinct = bytes(range(64))
        lines = [b"QROX_SIX invalid"] + [b"QROX_EIGHT "+row.hex().encode() for row in (shared, distinct)]
        self.assertEqual(extract(lines, 8), shared + distinct)
        self.assertEqual(passes(shared + distinct, 8), ({8: 8, 1: 64}, [80, 80]))
        with self.assertRaises(ValueError):
            extract([b"QROX_EIGHT "+shared[:48].hex().encode()], 8)
        with self.assertRaises(ValueError):
            passes(shared[:-1], 8)

    def test_five_position_verification(self):
        rows = bytes(range(8))*5
        lines = [b"QROX_SIX invalid", b"QROX_FIVE "+rows.hex().encode()]
        self.assertEqual(extract(lines, 5), rows)
        self.assertEqual(passes(rows, 5), ({5: 8}, [16, 8]))
        self.assertEqual(passes(bytes(range(40)), 5), ({1: 40}, [40, 40]))
        with self.assertRaises(ValueError):
            extract([b"QROX_FIVE "+bytes(range(48)).hex().encode()], 5)
        with self.assertRaises(ValueError):
            passes(bytes(range(48)), 5)

    def test_weighted_traffic_resets_at_layer_zero(self):
        first = bytes(range(8))*5
        step = first + bytes(range(40))*39
        expert = [10]+[1]*39
        self.assertEqual(verification_bytes(step*2, expert), (3440, 3280))
        for bad in (step[:-40], bytes(1600)):
            with self.assertRaises(ValueError):
                verification_bytes(bad, expert)
