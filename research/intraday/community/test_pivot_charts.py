"""Boundary checks for the extra chart intervals, outside the locked family."""

import unittest
import numpy as np
from bars import collapse
from execution import DAY, Case
from recipes import Signals
from pivot_charts import play, decisions


class Charts(unittest.TestCase):
    def setUp(self):
        self.b = np.tile(np.array([10_000_000] * 4 + [100_000], dtype="i4"), (DAY, 1))
        self.y = np.tile(
            np.array([1000, 1e6, 5, -1, 0, 0, 1010, 990, 1000, 0], dtype="f8"),
            (1440, 1),
        )

    def trade(self, tf, cap, side=1, reverse=()):
        z = np.asarray(reverse, dtype="i4")
        order = np.array([[0, side, 0, 0, 0, 0, 5]], "f8")
        s = Signals(order, z, z)
        _, r, _ = play(tf, cap, s, self.b, self.y, Case(0, 0), 0, 1)
        return r.iloc[0]

    def test_strict_profit(self):
        self.y[5, 0] = 1010.0
        self.y[10, 0] = 1010.001
        self.assertEqual(self.trade(5, True).exit, 602)

    def test_only_closed_chart_bar(self):
        self.y[5:, 0] = 1011.0
        for tf in (5, 15, 30):
            self.assertEqual(self.trade(tf, False).exit, tf * 60 + 2)
            self.assertEqual(self.trade(tf, True).exit, tf * 60 + 2)

    def test_uncapped_still_uses_reversal(self):
        self.assertEqual(self.trade(30, True, reverse=(300,)).exit, 14402)
        self.assertEqual(self.trade(30, False, reverse=(300,)).exit, 18002)

    def test_short(self):
        self.y[15, 0] = 989.0
        self.assertEqual(self.trade(15, True, -1).exit, 902)

    def test_missing_empty_and_future(self):
        rng = np.random.default_rng(42)
        price = 1000 + rng.normal(0, 1, 7 * 1440).cumsum()
        z = np.ones((len(price), 9))
        z[:, :4] = price[:, None] + [0.0, 1.0, -1.0, 0.3]
        z[1000] = np.nan
        for tf in (15, 5, 30):
            full = decisions(collapse(z, tf), tf)
            early = decisions(collapse(z[: 5 * 1440], tf), tf)
            for x, y in zip(full, early, strict=True):
                np.testing.assert_array_equal(x.iloc[: len(y)], y)
