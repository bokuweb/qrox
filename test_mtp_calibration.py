import unittest
from mtp_calibration import calibration


class CalibrationTest(unittest.TestCase):
    lines = """QROX_MTP_CAND 0 10 1 5 0.99 0.01
QROX_MTP_STEP 0 1 0.99
QROX_MTP_CAND 0 10 2 3 0.5 0.3
QROX_MTP_DROP 0 2 0.5
QROX_MTP_ACCEPT 0 1
QROX_MTP_CAND 0 12 1 8 0.96 0.02
QROX_MTP_STEP 0 1 0.96
QROX_MTP_CAND 0 12 2 4 0.6 0.2
QROX_MTP_DROP 0 2 0.6
QROX_MTP_ACCEPT 0 0""".splitlines()
    tokens = [9, 5, 3, 7, 4]

    def test_ignore_candidates_after_wrong_prefix(self):
        rows = calibration(self.lines, 10, self.tokens)
        self.assertEqual([(r['depth'], r['count'], r['matches']) for r in rows],
                         [('first', 2, 1), ('later', 1, 1)])

    def test_bad_alignment_or_trace(self):
        for lines in (self.lines[:-2], self.lines[1:], self.lines + self.lines,
                      self.lines[:-1] + ['QROX_MTP_ACCEPT 0 1']):
            with self.assertRaises(ValueError):
                calibration(lines, 10, self.tokens)
