from __future__ import annotations

import unittest
import numpy as np
import pandas as pd

from timing_guard import published, pieces, known_for_size


class TestClockBoundaries(unittest.TestCase):
    def test_calendar_and_release(self):
        bars = pd.DataFrame(
            dict(
                open_ms=[-60000, 0, 60000, 120000, 180000],
                E=[1, 60590, 120039, 179000, 200000],
                recv=[10, 60117, 120020, 179541, 220000],
            )
        )
        t = np.array([60000, 120000, 180000])
        offset = np.array([-100.5, 118, -19])
        z = published(bars, "open_ms", t, offset)
        self.assertEqual(z.recv.tolist(), [60590, 120138, 180000])
        self.assertEqual(bars.recv.iat[1], 60117)

    def test_tick_not_published_by_deadline(self):
        q = pd.DataFrame(
            dict(
                T=[59999, 60000, 120000],
                E=[60501, 60114, 121000],
                recv=[60401, 60061, 121040],
            )
        )
        z = published(q, "T", np.array([60000, 120000]), np.array([0, 105]))
        self.assertEqual(z.recv.tolist(), [60501, 60166])

    def test_freshness_is_not_backfilled(self):
        q = pd.DataFrame(
            dict(
                T=[58710, 58860, 118710],
                E=[58738, 59010, 118770],
                recv=[58740, 58880, 118800],
            )
        )
        grid = np.array([60000, 120000, 180000])
        np.testing.assert_array_equal(
            known_for_size(q, grid, np.zeros(3)), [False, True, True]
        )
        q = q.iloc[1:].drop(columns="T")
        self.assertFalse(known_for_size(q, grid, np.full(3, 180))[0])

    def test_all_seven_buckets(self):
        def state(net, side):
            n = np.array(net, float)
            return dict(
                net=n,
                pair=np.isfinite(n),
                side=np.array(side),
                want=np.array(side) != 0,
            )

        a = state([1, 2, 3, 4, None, None, None, 8], [1, 1, 1, -1, 0, -1, 0, 1])
        b = state([10, 20, None, None, 50, 60, None, 80], [1, -1, 0, 1, 1, 1, 0, 1])
        r = pieces(a, b, np.arange(8) < 7)
        for k in (
            "same",
            "opposite",
            "a_only_quiet",
            "a_only_unpriced",
            "b_only_quiet",
            "b_only_unpriced",
            "neither",
        ):
            self.assertEqual(r[k], 1)
        self.assertEqual(r["a_net"], 10)
        self.assertEqual(r["b_net"], 140)
        self.assertEqual(r["a_only_quiet_net"], 3)
        self.assertEqual(r["b_only_unpriced_net"], 60)
        self.assertEqual(r["opposite_a_net"] - r["opposite_b_net"], -18)


if __name__ == "__main__":
    unittest.main()
