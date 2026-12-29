from unittest import TestCase
import numpy as np
import pandas as pd
from open_peers import peers, clocks, setup, CAL


class TestPeerControls(TestCase):
    def test_calendar(self):
        c = clocks()
        for d, baseline in [("2025-03-07", 58), ("2025-03-10", 54), ("2025-12-25", -1)]:
            k = CAL.get_loc(d)
            self.assertEqual(c["NY"][k], baseline)
            self.assertEqual(c["weekend"][k], -1)
        self.assertEqual(c["weekend"][CAL.get_loc("2025-03-09")], 54)

    def test_nearest_with_tie_and_no_reuse(self):
        triggers = np.array([[0, 1, 0, 1, 0], [1, 1, 0, 1, 0]], dtype=bool)
        eligible = np.ones_like(triggers)
        eligible[1, 2] = False
        out, d = peers(triggers, eligible)
        np.testing.assert_array_equal(out, [[1, 0, 1, 0, 0], [0, 0, 0, 0, 1]])
        self.assertEqual(d, [1, 1, 4])

    def test_no_future_bar(self):
        df = pd.DataFrame(dict(open=np.full(192, 2.0), close=2.0, high=3.0, low=1.0))
        df.loc[55, "close"] = 4.0
        df.loc[55, "high"] = 5.0
        df.loc[63, "close"] = 9.0
        df.loc[96 + 55, "close"] = 9.0
        a, u, x = setup(df, np.array([54, -1]))
        self.assertEqual(a[0, 0], 56)
        self.assertEqual((u.sum(), x.sum()), (8, 1))
        self.assertTrue(x[0, 0])
        df.loc[54, "low"] = np.nan
        self.assertEqual(setup(df, np.array([54, -1]))[2].sum(), 0)
