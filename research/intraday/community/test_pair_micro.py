from __future__ import annotations

import unittest
import numpy as np
from pair_micro import Book, triggers, episode, SECOND


def book(offsets, mid, depth=1.0):
    v = np.empty((len(offsets), 22))
    v[:, 1] = np.rint(np.array(offsets) * SECOND)
    v[:, 0] = v[:, 1] - 10_000
    q = v[:, 2:].reshape(-1, 2, 5, 2)
    q[:, :, :, 1] = depth
    q[:, 0, :, 0] = np.array(mid)[:, None] - 0.05 - np.arange(5) * 0.05
    q[:, 1, :, 0] = np.array(mid)[:, None] + 0.05 + np.arange(5) * 0.05
    return Book(v)


class TestMicro(unittest.TestCase):
    def test_calendar(self):
        times = [1, 60, 60.1, 100, 159, 218, 279, 28000]
        a = book(times, [1000] * 8)
        b = book(times, [1003] * 8)
        hits, record = triggers([a, b], "ETH", 0)
        self.assertEqual(record["timepoints"], 8)
        self.assertEqual(record["triggers"], 6)
        self.assertEqual([x["t"] for x in hits], [60 * SECOND, 279 * SECOND])

    def test_resting(self):
        t = [62, 62.2, 62.3, 62.6, 64.0, 962, 963, 964]
        a = book(t, [1000] * 8)
        b = book(t, [1003, 1003] + [1000] * 6)
        e = triggers([a, b], "ETH", 0)[0][0]
        self.assertAlmostEqual(e["edge"], 2.9 / 1001.5 * 10000)
        fast = episode([a, b], e, 0, 100)
        self.assertTrue(fast["full"])
        self.assertAlmostEqual(fast["gross"], 0.249 * 2.8)
        self.assertGreater(fast["pnl"], 0.0)
        slow = episode([a, b], e, 1, 500)
        self.assertTrue(slow["one"])
        self.assertFalse(slow["full"])
        self.assertLess(slow["pnl"], 0.0)

    def test_new_depth_only(self):
        a = book([43, 43.2, 50], [100.0, 100.0, 100.0], 0.002)
        v, t = a.release(int(43.1 * SECOND), 0, 1, 12, 100 * SECOND)
        self.assertEqual(t, 50 * SECOND - 10000)
        self.assertAlmostEqual(
            v, (2 * sum(100 + 0.05 * i for i in range(1, 6)) + 200.15) * 0.001
        )
        with self.assertRaises(RuntimeError):
            a.release(42 * SECOND, 0, -1, 50, 45 * SECOND)

    def test_next_message_not_known(self):
        t = [200, 200.3, 200.4, 1100.1]
        a = book(t, [1000] * 4)
        b = book(t, [1003, 1000, 1000, 1000])
        e = triggers([a, b], "ETH", 0)[0][0]
        self.assertEqual(e["t"], 200 * SECOND)
        self.assertEqual(b.execution(200100000, 1, -1, 1, e["guard_bf"])[0], 1)
        self.assertEqual(b.execution(200300000, 1, -1, 1, e["guard_bf"])[0], 0)
