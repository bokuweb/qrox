import unittest
from route_mass import counts


class RouteMass(unittest.TestCase):
    def test_prompt_tail_and_decode(self):
        rows = [f"QROX_MASS {i} " + "0.125 "*8 for i in range(40)]
        result = counts([rows[-1]] + rows, 1)
        self.assertEqual(result[80], [0]*6+[40,0])
        self.assertEqual(result[90], [0]*7+[40])
        for invalid in (rows[1:], rows[::-1], rows+rows, ["QROX_MASS 0 nan"]+rows[1:]):
            with self.assertRaises(ValueError):
                counts(invalid, 1)
