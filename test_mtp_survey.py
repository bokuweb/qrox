import unittest
from mtp_survey import branch_bound, ideal_rounds, replay, survey, summary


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

    def test_gap_stops_after_current_guess(self):
        events = [self.lines[0].replace("0.99 0.01", "0.5 0.5"), *self.lines[1:]]
        policies = summary(events, 10, [1, 5, 4, 2])["gap_policies"]
        fixed, gated = policies[:2]
        self.assertEqual((fixed["attempts"], gated["attempts"]), (2, 1))
        self.assertEqual((fixed["accepted"], gated["accepted"]), (1, 1))
        self.assertEqual(gated["dropped"], 0)

    def test_mismatch_blocks_suffix(self):
        rows = survey(self.lines, 10, [1, 6, 3, 2])
        self.assertEqual(replay(rows, .4, .4, .5)['accepted'], 0)
        self.assertEqual(ideal_rounds(rows), 3)

    def test_oracle_can_stop_early(self):
        rows = [[(.9, True), (.7, False)], [(.9, True), (.8, True)], [(.8, False)]]
        self.assertEqual(ideal_rounds(rows), 2)
        self.assertEqual(replay(rows, .5, .5, .5)['rounds'], 3)

    def test_alternatives_stop_at_first_changed_token(self):
        extra = ["QROX_MTP_ALT 0 10 1 6 7 8", "QROX_MTP_ALT 0 10 2 4 5 6",
                 "QROX_MTP_ALT 0 11 1 3 5 6"]
        data = summary(self.lines + extra, 10, [1, 6, 3, 2])
        self.assertEqual(data["ranks"][0], [(.99, 2), (.5, 1)])
        self.assertEqual(data["branch_bounds"], [3, 2, 2, 2])
        self.assertEqual(branch_bound([[(.5, 0)]], 4), 2)
        for bad in [extra[:1], extra + extra, extra + ["QROX_MTP_ALT 0 12 1 4 5 6"]]:
            with self.assertRaises(ValueError):
                summary(self.lines + bad, 10, [1, 6, 3, 2])

    def test_seven_positions(self):
        lines = [f"QROX_MTP_CAND 0 {10+i} {d} {i+d} 0.99 0.01"
                 for i in range(7) for d in range(1, 8-i)]
        data = summary(lines, 10, list(range(9)), 7)
        self.assertEqual(data["branch_bounds"], [1])
        self.assertEqual(data["depth_bounds"], {1: 4, 2: 3, 4: 2, 7: 1})
        self.assertEqual(data["policies"][0]["widths"], [0]*7 + [1])
        with self.assertRaises(ValueError):
            summary(lines, 10, list(range(9)), 4)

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
