"""Causal selection and no-fill paths at the end of the observation calendar."""

import unittest
from datetime import timedelta
import numpy as np
import pandas as pd
from rank_decision import DATES, EARLY, screen
from rank_dec_signal import restricted, signal_day, CUT, DAYS
from rank_dec_replay import run, scope


class DecTest(unittest.TestCase):
    def test_decision_is_delayed(self):
        a = np.tile([1.0, 10e6, 5e6], (len(DATES), 1))
        until = DATES.get_loc(pd.Timestamp(EARLY))
        self.assertEqual(screen({"s": a}).iloc[0, 0], 10e6)
        a[until - 1 :] = np.nan
        masked = screen({"s": a})
        self.assertEqual(masked.iloc[0, 0], 10e6)
        self.assertTrue(np.isnan(masked.iloc[1, 0]))
        a[0] = np.nan
        self.assertTrue(np.isnan(screen({"s": a}).iloc[0, 0]))

    def test_decision_cutoff_matches_clock(self):
        t = CUT.value // 10**6
        self.assertTrue(restricted("GUAUSDT", t - 62000))
        self.assertFalse(restricted("BTCUSDT", t))
        self.assertFalse(restricted("GUAUSDT", t - 3600000))

    def test_premium_lookback_excludes_current_bar(self):
        data = {
            ("s", EARLY - timedelta(days=i), k): np.zeros((n, 9))
            for i in (0, 1)
            for k, n in (("premium", 288), ("premium1", 1440))
        }
        data["s", EARLY, "premium"][:3, 3] = -0.008
        data["s", EARLY, "premium1"][:15, 3] = -0.008
        a, b, _, _, errors = signal_day(data, "s", EARLY)
        self.assertEqual((a[0], b[1], b[2], errors.sum()), (0, 1, 0, 0))
        data["s", EARLY, "premium"][1, 3] = np.nan
        data["s", EARLY, "premium1"][9, 3] = np.nan
        v, b, _, _, _ = signal_day(data, "s", EARLY)
        self.assertTrue(np.isnan(v[1]))
        self.assertEqual(b[1], 0)

    def test_no_events_recognize_zero(self):
        row, ledger, path = run(None, [], "aggregate", 5)
        self.assertEqual((row["final"], len(ledger), len(path)), (1000, 0, DAYS))
        self.assertTrue((path.nav == 1000).all())
        self.assertEqual(
            scope(pd.DataFrame([dict(anchor=21 * 3600, symbol="s")])),
            [("s", 0), ("s", 1)],
        )


if __name__ == "__main__":
    unittest.main()
