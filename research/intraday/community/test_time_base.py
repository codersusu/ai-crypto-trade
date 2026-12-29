from unittest import TestCase
import numpy as np
from pandas.testing import assert_frame_equal
from execution import DAY, Case
from promo_model import dated
from recipes import Signals
from time_base import trim_minutes, assert_clock


class TestClock(TestCase):
    def test_epoch_and_collision(self):
        data = np.tile(np.array([10_000_000] * 4 + [100_000], dtype="i4"), (2 * DAY, 1))
        y = np.tile(
            np.array([1000, 1e6, 5, -1, 0, 0, 1010, 990, 1000, 0], dtype=float),
            (2880, 1),
        )
        empty = np.zeros(0, dtype="i4")
        fee = np.full(2880, 4.0)
        y[480, 3:6] = [28800, 0.005, 1000]
        y[1440, 3:6] = [DAY + 2, 0.006, 1000]  # Same second as opening.
        y[1500, 3:6] = [DAY + 3601, 0.001, 1000]
        y[1680, 3:6] = [DAY + 14402, 0.003, 1000]  # Same second as exit.
        y[2400, 3:6] = [DAY + 57601, 0.005, 1000]
        assert_clock(y)
        with self.assertRaises(AssertionError):
            assert_clock(y[1440:])
        z = trim_minutes(y, 1440)
        self.assertEqual((z[0, 3], z[1, 3], z[60, 3]), (2, -1, 3601))
        full = Signals(np.array([[1440.0, 1, 0, 0, 0, 0, 0]]), empty, empty)
        part = Signals(np.array([[0.0, 1, 0, 0, 0, 0, 0]]), empty, empty)
        x = dated(full, data, y, Case(), fee, 1, 2)
        p = dated(part, data[DAY:], z, Case(), fee[1440:], 0, 1)
        assert_frame_equal(
            x[0].reset_index(drop=True), p[0].reset_index(drop=True), check_exact=True
        )
        self.assertEqual((p[3]["settlements"], p[3]["collisions"]), (2, 2))
        self.assertAlmostEqual(p[0].paid.iat[0], 1.0)
        self.assertEqual(y[1440, 3], DAY + 2)
