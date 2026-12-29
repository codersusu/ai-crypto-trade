"""OHLC definitions and opening-range ticket comparisons."""

import unittest
import numpy as np
from bybit_boundaries import boundaries, compare


class TestClock(unittest.TestCase):
    def test_synthetic_previous(self):
        ticks = np.array([[101.0, 103.0, 100.0, 102.0], [107.0, 108.0, 106.0, 107.0]])
        prices = np.array([[101.0, 103.0, 100.0, 102.0], [102.0, 108.0, 102.0, 107.0]])
        d = boundaries(prices, ticks, np.array([102.0, 102.0]))
        self.assertEqual(
            (d["previous"], d["first"], d["both"], d["neither"]), (1, 1, 0, 0)
        )
        self.assertEqual(
            (d["inclusive_low"], d["inclusive_high"], d["inclusive_close"]), (2, 2, 2)
        )

    def test_entry_changes(self):
        a = np.array([[1500.0, 1.0, 200.0], [1515.0, 1.0, 200.0]])
        b = np.array([[1515.0, 1.0, 205.0], [1530.0, 1.0, 205.0]])
        d = compare(a, b)
        self.assertEqual((d["common"], d["stop_diff"], d["first_changed"]), (1, 1, 1))
        self.assertEqual((d["first_v5"], d["first_actual"]), (60, 75))
        d = compare(a, b[:0])
        self.assertEqual((d["no_actual"], d["first_changed"], d["v5_only"]), (1, 0, 2))

    def test_unchanged(self):
        a = np.array([[1545.0, 1.0, 200.0]])
        d = compare(a, a)
        self.assertEqual(
            (d["common"], d["v5_only"], d["actual_only"], d["first_changed"]),
            (1, 0, 0, 0),
        )
