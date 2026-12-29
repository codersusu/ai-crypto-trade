import unittest

import numpy as np
from execution import DAY, Case
from recipes import Signals
from stake import play


class Size(unittest.TestCase):
    def setUp(self):
        self.b = np.tile(np.array([10_000_000] * 4 + [100_000], dtype="i4"), (DAY, 1))
        self.y = np.tile(
            np.array([1000, 1e6, 5, -1, 0, 0, 1010, 990, 1000, 0], dtype="f8"),
            (1440, 1),
        )
        e = np.empty(0, dtype="i4")
        self.signal = Signals(np.array([[0, 1, 0, 0, 0, 0, 0]], "f8"), e, e)

    def simulate(self, pct):
        return play(pct, self.signal, self.b, self.y, Case(), 0, 1)

    def test_scale_and_revert(self):
        for size in (25, 75, 25):
            d, r, _, extra = self.simulate(size)
            self.assertAlmostEqual(r.lots.iloc[0], 10 * size)
            self.assertAlmostEqual(d.nav.iloc[-1], 1000 - 0.012 * size)
            self.assertAlmostEqual(extra["peak_open_fraction"], size * 1.0001 / 100)

    def test_prior_liquidity(self):
        self.y[0, 1] = 328901
        _, r, _, extra = self.simulate(75)
        self.assertEqual(extra["cap_previous"], 1)
        self.assertEqual(r.lots.iloc[0], 328)

    def test_second_cap(self):
        self.b[2, 4] = 8179
        _, r, _, extra = self.simulate(75)
        self.assertEqual(r.want.iloc[0], 750)
        self.assertEqual(r.lots.iloc[0], 81)
        self.assertAlmostEqual(extra["opened"], 81.0081)

    def test_reject_large_minimum(self):
        self.y[0, 2] = 400.0
        d, r, _, _ = self.simulate(25)
        self.assertEqual(len(r), 0)
        self.assertEqual(d.too_small.iloc[0], 1)
        self.assertEqual(len(self.simulate(75)[1]), 1)
