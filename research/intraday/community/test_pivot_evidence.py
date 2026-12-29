"""Small independent checks on the transfer and attribution ledgers."""

import unittest
import numpy as np
import pandas as pd

from pivot_evidence import WEEK, attribution, evaluate, interval, pnl


class Transfer(unittest.TestCase):
    def setUp(self):
        self.p = np.full(WEEK + 900, 100.0)
        self.p[61] = 110.0
        self.p[60] = self.p[0] = 999.0
        self.f = np.full(len(self.p), 5.0)
        self.f[61] = 2.0
        self.r = pd.DataFrame(
            dict(sec=[60, 3660], rate=[0.1, 0.001], px=[100.0, 110.0])
        )

    def test_wait_and_old_owner_pays(self):
        out = pnl(self.p, self.f, self.r, np.array([0]), np.array([1]), 60)[0]
        self.assertAlmostEqual(out[0], 1000.0)
        self.assertAlmostEqual(out[1], 2.1)
        self.assertAlmostEqual(out[2], 5 * 1.0001 + 2 * 1.09989)
        self.assertAlmostEqual(out[3], -11.0)
        self.assertAlmostEqual(out[4], (109.989 - 100.01 - 0.11) * 100 - out[2])

    def test_short(self):
        out = pnl(self.p, self.f, self.r, np.array([0]), np.array([-1]), 60)[0]
        self.assertAlmostEqual(out[0], -1000.0)
        self.assertAlmostEqual(out[3], 11.0)
        self.assertAlmostEqual(
            out[4], (99.99 - 110.011 + 0.11) * 100 - 5 * 0.9999 - 2 * 1.10011
        )

    def test_week_and_nonmatches(self):
        trigger = np.array([[0, 1], [15, -1], [900, 1]])
        target = np.array([[0, -1], [15, -1]])
        self.p[16] = np.nan
        out = evaluate(trigger, target, self.p, self.f, self.r, 60)
        self.assertEqual(list(out.local), [0, 1, 0])
        self.assertEqual(list(out.opposite), [1, 0, 0])
        self.assertTrue(np.isnan(out.net[1]) and np.isnan(out.week[2]))
        self.assertEqual(out.difference.count(), 1)
        self.assertAlmostEqual(out.week[0], -12.0)
        self.assertAlmostEqual(out.difference[0], out.net[0] + 12.0)

    def test_resample_signals_not_means_of_days(self):
        frame = pd.DataFrame(dict(minute=[90, 120, 1450], net=[3.0, 1.0, -1.0]))
        out = interval(frame, "net", 0, np.array([[0.5, 0.5, 0.0], [0, 0, 1.0]]))
        np.testing.assert_array_equal(out, (1.0, 1.0, 1))

    def test_attribution_entry_date(self):
        z = pd.DataFrame(
            dict(
                side=[1, -1],
                gross=[20, 2],
                cost=[2, 2],
                fee=[5, 5],
                received=[0, 1],
                paid=[1, 0],
                turnover=[2000, 2000],
                before=[1000, 1012],
                after=[1012, 1008],
                entry=[365 * 86400 - 60, 365 * 86400 + 400],
                exit=[365 * 86400 + 120, 365 * 86400 + 500],
            )
        )
        a = attribution(z)
        row = a[(a.side == "both") & (a.span == "all")].iloc[0]
        self.assertEqual(row.net, 8.0)
        self.assertEqual(row.ex_year, -4.0)
        self.assertEqual(
            set(a.loc[a.span == "month", "entry_period"]), {"2021-12", "2022-01"}
        )
