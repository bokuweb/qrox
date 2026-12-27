import unittest

from verify_traffic import expert_traffic


class ExpertTrafficTest(unittest.TestCase):
    def test_prompt_excluded_and_rejected_rows_included(self):
        sizes = list(range(1, 41))
        lines = ["QROX_VERIFY_ROUTE 39 1 8", "QROX_MTP_STEP 0 1 0.9"]
        lines += [f"QROX_VERIFY_ROUTE {i} 2 {8+i%9}" for i in range(40)]
        lines += ["QROX_MTP_ACCEPT 0 0", "QROX_MTP_SKIP 0"]
        lines += [f"QROX_VERIFY_ROUTE {i} 1 8" for i in range(40)]
        samples = [([0.9], 0), ([], 0)]
        self.assertEqual(expert_traffic(lines, samples, sizes),
                         (sum((16+i%9)*s for i, s in enumerate(sizes)), 24*sum(sizes)))
        for bad in ("", "QROX_VERIFY_ROUTE 38 1 8", "QROX_VERIFY_ROUTE 39 1 9",
                    "QROX_VERIFY_ROUTE 39 2 8", "QROX_MTP_SKIP 1"):
            with self.assertRaises(ValueError):
                expert_traffic(lines[:-1]+[bad], samples, sizes)
