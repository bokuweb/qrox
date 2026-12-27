import unittest

from six_routes import analyze


class SixRoutes(unittest.TestCase):
    launches = ["launch_slot_: processing task"]*6
    step = [f"QROX_VERIFY_ROUTE {i} 6 {8 if i == 0 else 48}" for i in range(40)]

    def test_weight_by_layer_and_skip_setup(self):
        lines = self.step[:2] + self.launches + self.step*2
        result = list(analyze(lines, 60, [39]+[1]*39))
        self.assertEqual(result, [(6, 2, 47, 1-56/96, 374)])

    def test_reject_partial_or_mixed(self):
        for step in (self.step[:-1], self.step[1:], ["QROX_VERIFY_ROUTE 0 1 8"]+self.step[1:]):
            with self.assertRaises(ValueError):
                list(analyze(self.launches+step, 60, [1]*40))

    def test_partial_prompt_outputs(self):
        tail = ["QROX_VERIFY_ROUTE 39 2 8"]
        omitted = []
        lines = self.launches + tail + self.step[:-1] + tail + self.step
        self.assertEqual(list(analyze(lines, 60, [39]+[1]*39, omitted))[0][:2], (6, 1))
        self.assertEqual(omitted, [(0, 2), (6, 2)])
