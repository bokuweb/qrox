import unittest

from expert_budget import plan, profile


class ExpertBudget(unittest.TestCase):
    def test_exact_budget(self):
        # The second layer benefits more from a third expert.
        rows = [[5, 4, 3, 2, 1, 0, 0], [9, 1, 1, 1, 1, 1, 0]]
        self.assertEqual(plan(rows, 5), "23")
        self.assertEqual(plan(rows, 16), "88")
        with self.assertRaises(ValueError):
            plan(rows, 3)

    def test_trace(self):
        lines = ["QROX_TAIL 39 1 1 1 1 1 1 1"]
        for i in range(40):
            for name in ("gate", "up", "down"):
                lines.append(f"QROX_LAYER_US blk.{i}.ffn_{name}_exps.weight 10")
            lines.extend([f"QROX_TAIL {i} 4 4 3 2 1 0 0", f"QROX_FFN_CHANGE {i} 1 1 2"])
        costs, errors = profile(lines, 1)
        self.assertEqual(costs, [30]*40)
        self.assertEqual(errors[0], [.5, .375, .25, .125, 0, 0, 0])
        for bad in (lines[:-1], lines[1:4]+lines[5:], lines[:-1]+["QROX_FFN_CHANGE 39 1 nan 1"]):
            with self.assertRaises(ValueError):
                profile(bad, 1)
