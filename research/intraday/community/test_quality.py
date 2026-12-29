"""Checks for side, clock, partial exit pairing and fixed funding exposure."""

import unittest
import numpy as np
import pandas as pd
from order_quality import feed, price_path, runs, scheduled, US0
from quotes import DELAYS


class Tests(unittest.TestCase):
    def setUp(self):
        self.h = pd.DataFrame(
            dict(
                rule=["one", "two"],
                population=["primary", "primary"],
                entry=[2, 62],
                exit=[124, 121],
                minute=[0, 1],
                lots=[4, 5],
                entry_px=[100.01, 99.99],
                after=[1001, 999],
                before=[1000, 1000],
                side=[1, -1],
                parts=[2, 1],
            )
        )
        self.f = pd.DataFrame(
            dict(
                trade=[0, 1, 0, 1, 0],
                reference=[100.0] * 5,
                price=[100.01, 99.99, 99.99, 100.01, 99.99],
                why=[0, 0, 5, 1, 1],
                wanted=[0.007, 0.005, 0.002, 0.005, 0.002],
                lots=[4, -5, -2, 5, -2],
            )
        )
        a = np.zeros((1440, len(DELAYS), 6))
        a[:, :, 0] = US0 + np.arange(1440)[:, None] * 60_000_000 + DELAYS * 1000
        a[:, :, 2:] = [99.99, 0.01, 100.01, 0.01]
        self.a = a

    def test_schedule(self):
        x = scheduled(self.h, self.a, (np.array([180000]), np.array([0.0, 0.04])))
        first = x[0]
        self.assertEqual(len(feed("ETHUSDT")), 381)
        self.assertTrue(first.all_entry.all())
        s = first.loc[first.delay_ms == 2000]
        self.assertAlmostEqual(
            s.net.iloc[0], (-0.02 * 10000 - 0.04 * 10000 - 5 * 200) / 100.01
        )
        self.assertAlmostEqual(
            s.net.iloc[1], (-0.02 * 10000 + 0.04 * 10000 - 5 * 200) / 99.99
        )
        self.assertTrue((s.relative_2s == 0).all())
        edge = self.h.copy()
        edge["minute"] = 1439
        latest = scheduled(edge, self.a, (np.array([], int), np.array([0.0])))[0]
        self.assertFalse(latest.all_entry.any())
        self.assertFalse(latest.same_day.any())
        self.assertTrue(latest.net.isna().all())

    def test_legs(self):
        ts = np.array([2, 62, 64, 121, 124])
        self.a[2, 6, 3] = 0.001
        priced = np.column_stack(
            price_path(self.a, ts, np.sign(self.f.lots.to_numpy()))
        )
        out = list(runs(self.h, self.f, priced))
        total = out[0]
        self.assertEqual(total["complete"], 1)
        self.assertEqual(total["population"], "primary")
        self.assertEqual(total["entry_full"], 2)
        self.assertEqual(total["paired_base"], -1)
        self.assertEqual(total["paired_quote"], -1)
        self.assertEqual(total["delta"], 0)
        self.assertEqual(out[3]["entry_full"], 1)
        priced[-1, 1] = 0.003
        both = list(runs(self.h, self.f, priced))[0]
        self.assertEqual(both["complete"], 2)
        self.assertAlmostEqual(both["avg_cross"], 1.0)
        self.assertEqual(both["paired_legs"], 5)

    def test_stamp(self):
        a = self.a
        a[0, 2, 4] = 101.0
        a[0, 3, 4] = 102.0
        a[0, 4, 4] = 103.0
        a[0, 61, 4] = 104.0
        a[1, 0, 4] = 105.0
        target = np.array([0, 1, 2, 59, 60])
        price, _, age, _ = price_path(a, target, np.ones(5))
        np.testing.assert_array_equal(price, [100.01, 102.0, 103.0, 104.0, 105.0])
        self.assertFalse(age.any())


if __name__ == "__main__":
    unittest.main()
