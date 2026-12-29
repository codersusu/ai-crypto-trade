"""Time and price guards for the observed forced-order sample."""

import unittest
import numpy as np
import pandas as pd
from snapshots import U, HOUR, select, times, trade, field_book, runs, summarize


class TestSnapshots(unittest.TestCase):
    def events(self):
        stamp = np.array([5, 80, 120, 181, 300, 340, 2700, 3601, 3800]) * U
        return pd.DataFrame(
            dict(
                timestamp=stamp,
                local_timestamp=stamp + 300001,
                side="sell",
                price=100.0,
                amount=[100, 100, 100, 100, 45, 100, 100, 100, 100],
            )
        )

    def test_quiet(self):
        y, r = select(self.events(), 0, 2 * HOUR, 50.0, 0.1, 5.0)
        self.assertEqual(list(y.timestamp // U), [80, 181, 340, 3800])
        self.assertEqual((r["observed"], r["large"], r["boundary"]), (9, 8, 2))
        self.assertEqual(list(times(y, None)), [80, 181, 340, 3800])
        self.assertEqual(list(times(y, 500)), [81, 182, 341, 3801])
        self.assertEqual(list(times(y, 2000)), [83, 184, 343, 3803])
        self.assertTrue(y.side.eq(1).all())

    def test_unmatched_and_stale(self):
        y, _ = select(self.events(), 0, 2 * HOUR, 50.0, 0.1, 5.0)
        g = pd.DataFrame(
            dict(
                T=np.array([81000, 81001, 981000, 182000]),
                E=0,
                ask1p=[100.0, 999.0, 103.0, 100.0],
                ask1q=2.0,
                bid1p=99.0,
                bid1q=0.99,
            )
        )
        book = field_book(g)
        n, x = trade(y, book, 500, y.side.to_numpy(), 0.5)
        self.assertEqual(
            (n["paired"], n["thin_exit"], n["stale_entry"], n["stale_exit"]),
            (0, 1, 2, 1),
        )
        n, x = trade(y, book, 500, y.side.to_numpy(), 1.0)
        self.assertEqual(n["paired"], 1)
        self.assertEqual(x["px"][0], 100.0)
        self.assertAlmostEqual(x["net"][0], -100.0 - 9.95)
        t = runs(
            y,
            book,
            dict(asset="BTC", symbol="BTCUSDT", slot=1, day="a", signals=len(y)),
        )
        s = summarize(pd.DataFrame(t), False)
        self.assertEqual(len(s), 20)
        self.assertTrue(s.common.le(s.paired).all())
