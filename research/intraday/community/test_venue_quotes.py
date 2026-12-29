"""Synthetic book regressions for holding matched base units across venues."""

import unittest
import numpy as np
import pandas as pd

from venue_quotes import execution, funded, JAN, epoch_ms


class DepthTests(unittest.TestCase):
    def setUp(self):
        n = 6
        self.grid = epoch_ms(JAN) + np.arange(n) * 60000 + 2000
        self.grid[5] += 86400000
        a = np.zeros((n, 2, 5, 2))
        a[:, 0, :, 0] = 99 - np.arange(5)
        a[:, 1, :, 0] = 101 + np.arange(5)
        a[:, :, :, 1] = 1.0
        self.book = dict(
            info=dict(symbol="ETHUSDT"),
            mid=np.full(n, 100.0),
            a=a,
            age=np.zeros(n),
            valid=np.ones(n, bool),
        )
        self.q = np.array([2.0, 1.0, 1.0, 1.0, 1.0, 1.0])
        self.r = pd.DataFrame(
            dict(sec=[2, 62, 122], rate=[0.1, 0.2, -0.01], px=[100.0, 100.0, 100.0])
        )

    def test_quantity_stays_constant_and_ages(self):
        self.book["age"][3] = 5100
        self.book["a"][1, 0, :, 1] = 0.25
        r = execution(self.book, self.grid, self.q, self.r, 1, 1, 1, 5)
        # 1.25 units at exit cannot cover 2 units, despite expected next entry of 1.
        self.assertTrue(r["exit_thin"][0])
        self.assertFalse(r["matched"][0])
        self.assertTrue(r["matched"][1])
        self.assertTrue(r["exit_stale"][2])
        self.assertFalse(r["same"][4])
        self.assertFalse(r["same"][5])
        self.assertAlmostEqual(r["funding"][1], 1.0 / 101.0 * 1e4)

    def test_exact_fees_and_sign(self):
        r = execution(self.book, self.grid, self.q, self.r, 1, -1, 1, 1)
        self.assertAlmostEqual(r["gross"][0], -3 / 98.5 * 1e4)
        self.assertAlmostEqual(r["fees"][0], 5 * (1 + 101.5 / 98.5))
        self.assertAlmostEqual(r["funding"][0], 20.0 / 98.5 * 1e4)
        self.assertTrue(r["matched"][0])
        self.assertAlmostEqual(r["friction"][0], 3.0 / 98.5 * 1e4 + r["fees"][0])
        np.testing.assert_array_equal(
            funded(self.r, np.array([2, 10]), np.array([62, 123])), [20, 19]
        )

    def test_expired_book_and_reduce_only(self):
        self.book["valid"][2] = False
        self.book["mid"][1] = 1.0
        self.book["a"][1, :, :, 0] *= 0.01
        self.q[0] = 0.25
        r = execution(self.book, self.grid, self.q, self.r, 1, 1, 0.5, 1)
        self.assertTrue(r["matched"][0])
        self.assertFalse(r["entered"][1])
        self.assertTrue(r["missing"][2])


if __name__ == "__main__":
    unittest.main()
