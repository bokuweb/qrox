import unittest

from mtp_profile import continuation, rounds


class MtpProfileTest(unittest.TestCase):
    def test_interleaved_sequences(self):
        lines = """QROX_MTP_STEP 1 1 0.30
QROX_MTP_STEP 0 1 0.80
QROX_MTP_STEP 1 2 0.10
QROX_MTP_ACCEPT 0 0
QROX_MTP_ACCEPT 1 2"""
        self.assertEqual(list(rounds(lines.splitlines())), [([.8], 0), ([.3, .1], 2)])

    def test_only_first_cut_counts(self):
        samples = [([.3, .2, .1], 2), ([.5, .7], 2), ([.4, .6], 0)]
        self.assertEqual(continuation(samples, .5), (3, 1))

    def test_incomplete_log(self):
        with self.assertRaises(ValueError):
            list(rounds(["QROX_MTP_STEP 0 1 0.8"]))

    def test_inconsistent_counts(self):
        with self.assertRaises(ValueError):
            list(rounds(["QROX_MTP_STEP 0 1 0.8", "QROX_MTP_ACCEPT 0 2"]))
