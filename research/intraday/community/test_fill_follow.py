"""Prevent hidden holding-time selection and quantity drift in vote transfer."""

from __future__ import annotations

import unittest
import numpy as np
from fill_follow import schedule, scenarios, H
from execution import replay
from ledger import verify
from test_grid import arrays
from test_public_fills import month, sample, DAY, M
from fill_tables import descriptive, streak, follow, align_risk
from fill_cohorts import transfer


class TransferTests(unittest.TestCase):
    def test_vote_closes_first(self):
        v = np.zeros((1440, 2), "i4")
        v[0] = [1, 2]
        v[10] = [3, 3]
        v[12] = [5, 0]
        v[63] = [4, 2]
        v[-5] = [3, 0]
        e = schedule(v, 60)
        np.testing.assert_array_equal(e.tickets[:, 0], [1, 64])
        np.testing.assert_array_equal(e.tickets[:, 1], [-1, 1])
        np.testing.assert_array_equal(e.long_close, [61, 124])
        np.testing.assert_array_equal(e.short_close, [61, 124])

    def test_delays_and_horizons(self):
        tape, y = arrays()
        v = np.zeros((1440, 2), "i4")
        v[5::300, 0] = 1
        for h in H:
            e = schedule(v, h)
            for scenario in scenarios("USDC").values():
                d, r, f = replay(e, tape, y, scenario, 0, 1)
                self.assertEqual(len(r), len(e.tickets))
                np.testing.assert_array_equal(r.exit - r.entry, np.full(len(r), h * 60))
                self.assertTrue((r.entry == r.minute * 60 + scenario.delay).all())
                verify(d, r, f, scenario, y, tape)

    def test_monthly_accounting_and_inactivity(self):
        orders = [
            sample(
                i * DAY + np.array([M, 21 * M, 30 * M, 53 * M]),
                [1, -1, 1, -1],
                [100, 103, 103, 104],
            )
            for i in range(5)
        ]
        raw = month(orders)
        empty = raw.iloc[:0][["key"]].assign(market=0, backstop=0)
        r = align_risk(raw, empty)
        a = descriptive(r)
        self.assertEqual(a["liquidation_flags"], 0)
        self.assertEqual(a["both_roles"], 0)
        self.assertAlmostEqual(a["actual_fee_bp"], 4.0)
        self.assertEqual(a["positive"], 1)
        self.assertEqual(a["cycles"], 10)
        self.assertEqual(streak(r, [r, r])["won_three"], 1)
        z = follow(transfer(r, r.iloc[:0]))
        self.assertEqual(z["quiet"], 1)
        self.assertEqual(z["positive"], 0)
        self.assertEqual(z["share"], 0)
        self.assertTrue(np.isnan(z["active_share"]))


if __name__ == "__main__":
    unittest.main()
