from unittest import TestCase
import numpy as np
from pandas.testing import assert_frame_equal
from execution import DAY, Case
from promo_model import dated
from recipes import Signals
from post_model import replay, variants, price_units


class TestPosted(TestCase):
    def setUp(self):
        self.b = np.tile(
            np.array([10_000_000] * 4 + [100_000], dtype="i4"), (2 * DAY, 1)
        )
        self.y = np.tile(
            np.array([1000, 1e6, 5, -1, 0, 0, 1010, 990, 1000, 0], dtype=float),
            (2880, 1),
        )
        self.empty = np.zeros(0, dtype="i4")
        self.long = Signals(
            np.array([[120.0, 1, 0, 0, 0, 0, 0]]), self.empty, self.empty
        )
        self.v = variants("USDT")
        self.q = np.full(len(self.y), 5.0)

    def sim(self, case="posted", book=None):
        return replay(
            book or self.long, self.b, self.y, self.v[case], self.q, 0, 2, 1000
        )

    def test_rounding(self):
        x = price_units(
            [1000.0, 1000.0, 1000.01, 1000.01], np.array([1, -1, 1, -1]), 1000
        )
        np.testing.assert_array_equal(x, [9998000, 10002000, 9998000, 10003000])

    def test_limits_are_not_fills(self):
        self.b[7202, 2] = 9_998_000
        d, r, _, _, s, w = self.sim()
        self.assertEqual(
            (len(r), w[0], s["expired"], d.nav.iat[-1]), (0, -2, 1, 1000.0)
        )
        t = self.sim("touch")[1]
        self.assertEqual((t.entry.iat[0], t.lots.iat[0]), (7202, 250))

    def test_cancel_race_and_expiry(self):
        self.b[7257, 2] = 9_997_000
        self.assertEqual(self.sim()[-1][0], -2)
        self.b[7256, 2] = 9_997_000
        d, t, f, _, s, _ = self.sim()
        self.assertEqual(
            (s["cancel_lag"], t.entry.iat[0], t.exit.iat[0]), (1, 7256, 21656)
        )
        self.assertEqual(f.request.iloc[0], 7202)
        self.assertAlmostEqual(
            d.nav.iat[-1],
            1000 - 0.25 * 999.8 * 0.0002 + 0.25 * 0.1 - 0.25 * 999.9 * 0.0005,
        )

    def test_last_before_and_rejection(self):
        self.b[7201, 3] = 9_997_000
        self.b[7203, 2] = 9_995_000
        self.assertEqual(self.sim()[-1][0], -3)
        self.b[7197:7202] = 0
        self.assertEqual(self.sim()[-1][0], -4)
        self.assertEqual(self.sim("admit_all")[-1][0], 3)

    def test_first_cross_makes_or_breaks(self):
        self.b[7202:7206, 2] = 9_997_000
        self.b[7202, 4] = 90
        self.assertEqual(self.sim()[-1][0], -1)
        self.assertEqual(self.sim("fifo")[1].lots.iat[0], 250)
        self.b[7202, 4] = 1000
        self.assertEqual(self.sim()[1].lots.iat[0], 10)

    def test_short_budget_and_exit(self):
        self.b[7203, 1] = 10_009_000
        short = Signals(
            np.array([[120.0, -1, 1000.5, 0, 0, 0, 0]]), self.empty, self.empty
        )
        _, t, f, _, _, _ = self.sim(book=short)
        self.assertEqual(t.lots.iat[0], 249)
        self.assertAlmostEqual(f.price.iat[0], 1000.2)
        self.assertEqual((t.exit.iat[0], t.reason.iat[0]), (7206, 3))
        self.assertAlmostEqual(f.price.iat[-1], 1000.1)

    def test_live_position_blocks_signal(self):
        self.long.tickets = np.array(
            [[120.0, 1, 0, 0, 0, 0, 0], [121.0, -1, 0, 0, 0, 0, 0]]
        )
        self.b[7202, 2] = 9_995_000
        self.assertEqual(self.sim()[-1].tolist(), [2, -7])

    def test_active_equivalence_at_same_price_and_time(self):
        self.b[7202, 0] = 9_998_000
        self.b[7202, 2] = 9_997_000
        self.q[240:] = 4.0
        self.y[130, 3:6] = [7800, 0.0001, 1000]
        self.v["same"] = self.v["taker_rate"].__class__(-1.0, 0.0)
        x = self.sim("same")
        z = dated(self.long, self.b, self.y, Case(cost=0.0), self.q, 0, 2)
        for actual, ref in zip(x[:3], z[:3], strict=True):
            assert_frame_equal(actual, ref, check_exact=True)
        self.assertEqual(x[3]["settlements"], 1)
