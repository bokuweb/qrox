from math import gcd
import unittest

from cluster_routes import partition


class ClusterRoutesTest(unittest.TestCase):
    def test_uniform(self):
        for rows in (512,1024,2048):
            for record in (bytes(range(8))*6, bytes(range(48))):
                for workers in (2,32):
                    old, visits, peak = partition(record, rows, workers)
                    experts = len(set(record))
                    self.assertEqual(old, workers*experts)
                    # The partitions share gcd(workers, experts)-1 interior cuts.
                    self.assertEqual(visits, workers+experts-gcd(workers, experts))
                    self.assertEqual(peak, 1)

    def test_invalid(self):
        for record in (bytes(48), bytes(range(47))):
            with self.assertRaises(ValueError):
                partition(record, 512, 32)
