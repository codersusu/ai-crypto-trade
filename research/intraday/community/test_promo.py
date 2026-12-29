from datetime import date
import unittest
import numpy as np
from pandas.testing import assert_frame_equal
from recipes import Signals
from execution import replay, Case, DAY
from promo_model import curve, dated


class TestEffectiveFees(unittest.TestCase):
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

    def test_calendar(self):
        x = curve(date(2024, 4, 3), 2)
        np.testing.assert_array_equal(x[[749, 750]], [4.5, 1.7])
        y = curve(date(2024, 7, 3), 2)
        np.testing.assert_array_equal(y[[749, 750]], [1.7, 5])
        self.assertEqual(curve(date(2024, 8, 2), 1, optimistic=True)[0], 1.7)
        y = curve(date(2025, 9, 11), 1, cautious=True)
        np.testing.assert_array_equal(y[[959, 960]], [4, 2.75])
        y = curve(date(2025, 12, 10), 1)
        np.testing.assert_array_equal(y[[479, 480]], [2.75, 4.0])

    def test_switch_while_open(self):
        x = curve(date(2025, 3, 5), 2)
        d, r, f, _ = dated(self.long, self.b, self.y, Case(cost=0), x, 0, 2)
        self.assertEqual(list(f.second), [7202, 21602])
        self.assertAlmostEqual(d.nav.iat[-1], 1000.0 - 0.225)
        self.assertAlmostEqual(r.fee.iat[0], 0.225)

    def test_partial_exits_across_boundary(self):
        x = np.full(2880, 5.0)
        x[361:] = 1.7
        self.b[21602, 4] = 10000
        self.b[21603:21660, :] = 0
        d, r, f, _ = dated(self.long, self.b, self.y, Case(cost=0), x, 0, 2)
        self.assertEqual(list(f.second), [7202, 21602, 21660])
        np.testing.assert_allclose(f.fee, [0.125, 0.05, 0.0255])

    def test_frozen_engine_equal(self):
        self.b[21602, 4] = 15000
        self.y[360, 3:6] = [21602, 0.001, 1000]
        self.long.tickets[0, 1] = -1
        for delay, bp in [(2, 4.0), (10, 5.0), (120, 1.7)]:
            p = Case(bp, 1, delay)
            ref = replay(self.long, self.b, self.y, p, 0, 2)
            v = dated(self.long, self.b, self.y, p, np.full(2880, bp), 0, 2)
            for a, b in zip(ref, v[:3], strict=True):
                assert_frame_equal(a, b, check_exact=True)
