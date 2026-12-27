import unittest
from mtp_survey import ideal_rounds, replay, survey, summary


class SurveyTest(unittest.TestCase):
    lines = """QROX_MTP_CAND 0 10 1 5 0.99 0.01
QROX_MTP_CAND 0 10 2 3 0.5 0.3
QROX_MTP_CAND 0 11 1 4 0.9 0.1""".splitlines()

    def test_bonus_and_drop(self):
        rows = survey(self.lines, 10, [1, 5, 4, 2])
        self.assertEqual(replay(rows, .8, .95, .95),
                         dict(widths=[1, 1, 0, 0, 0], rounds=2, verified_rows=3, attempts=2, accepted=1, dropped=1))
        self.assertEqual(replay(rows, .8, .95, 1)['attempts'], 1)
        self.assertEqual(ideal_rounds(rows), 2)

    def test_mismatch_blocks_suffix(self):
        rows = survey(self.lines, 10, [1, 6, 3, 2])
        self.assertEqual(replay(rows, .4, .4, .5)['accepted'], 0)
        self.assertEqual(ideal_rounds(rows), 3)

    def test_oracle_can_stop_early(self):
        rows = [[(.9, True), (.7, False)], [(.9, True), (.8, True)], [(.8, False)]]
        self.assertEqual(ideal_rounds(rows), 2)
        self.assertEqual(replay(rows, .5, .5, .5)['rounds'], 3)

    def test_incomplete(self):
        for lines in [self.lines[:-1], self.lines[1:], self.lines * 2]:
            with self.assertRaises(ValueError):
                survey(lines, 10, [1, 5, 4, 2])

    def test_width_accounting(self):
        data = summary(self.lines, 10, [1, 5, 4, 2])
        self.assertEqual(data['serial_rounds'], 3)
        for policy in data['policies']:
            widths = policy['widths']
            self.assertEqual(sum(widths), policy['rounds'])
            self.assertEqual(sum((i+1)*n for i,n in enumerate(widths)), policy['verified_rows'])
            self.assertEqual(policy['attempts'] - policy['dropped'],
                             policy['verified_rows'] - policy['rounds'])
