"""Event admission and inventory overlap for the fixed-stake experiment."""

import unittest
import numpy as np
from first_cash import DAY, allocate, bounds


class CashTest(unittest.TestCase):
    def simulate(
        self, symbols, start, end, money=None, closing=None, cap=8, days=1, filled=None
    ):
        n = len(symbols)
        return allocate(
            symbols,
            start,
            end,
            filled if filled is not None else [True] * n,
            np.asarray(money if money is not None else [0] * n),
            np.asarray(closing if closing is not None else [0] * n),
            0,
            days,
            cap,
        )

    def test_same_second_and_coin(self):
        take, _, c, p = self.simulate("AAAB", [3, 10, 11, 11], [10, 12, 15, 20])
        self.assertEqual(list(take), [True, False, True, True])
        self.assertEqual((c["busy"], p), (1, 2))

    def test_partial_and_empty_reservation(self):
        take, _, c, p = self.simulate(
            "ABC", [1, 1, 2], [1, 1, 3], filled=[False, True, True], cap=1
        )
        self.assertEqual(list(take), [False, False, True])
        self.assertEqual((c["empty"], c["full"], p), (1, 1, 1))

    def test_day_pause_and_restart(self):
        take, nav, c, p = self.simulate(
            "ABC",
            [0, DAY, 2 * DAY],
            [DAY + 1, DAY + 2, 2 * DAY + 3],
            money=[5, 999, -3],
            closing=[-220, 0, 0],
            days=3,
        )
        self.assertEqual(list(take), [True, False, True])
        self.assertEqual((c["paused"], p), (1, 1))
        np.testing.assert_array_equal(nav, [780, 1005, 1002])

    def test_cash_pause_despite_open_gain(self):
        take, nav, c, p = self.simulate(
            "ABC",
            [0, 5, DAY],
            [3, DAY + 3, DAY + 4],
            money=[-205, 30, -25],
            closing=[0, 25, 0],
            days=2,
        )
        self.assertEqual(list(take), [True, True, False])
        self.assertEqual((c["paused_days"], p), (1, 1))
        np.testing.assert_array_equal(nav, [820, 825])

    def test_future_exit_cannot_change_earlier_order(self):
        for gain in [-500, 500]:
            take, _, _, _ = self.simulate(
                "AB",
                [0, DAY],
                [DAY + 3, DAY + 2],
                money=[gain, 20],
                closing=[5, 0],
                days=2,
            )
            self.assertEqual(list(take), [True, True])

    def test_extreme_envelope(self):
        # One long and a double-sized short with the same mark.
        lo, hi, exposure = bounds(
            np.array([1.0, 0.0]),
            0,
            1,
            np.array([100.0, 100.0]),
            np.array([0.1, 0.2]),
            np.array([1.0, -2.0]),
            np.array([-18.0, 2.0]),
            np.array([True, True]),
            np.array([0, 0]),
            np.array([0, 1]),
            np.array([[100, 110, 95, 101]] * 2),
            np.array([0.0, -1.0]),
        )
        self.assertAlmostEqual(lo[0], -18 - 20 - 0.2 - 1)
        self.assertAlmostEqual(hi[0], 10 + 1 - 0.1 + 10 - 0.2)
        self.assertEqual(exposure[0], 330)
        self.assertEqual(lo[1], 0)
