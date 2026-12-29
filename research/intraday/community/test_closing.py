from datetime import date
import unittest
import numpy as np
from closing import signs, minutes, prices, ticket, fixing
from recipes import W
from execution import replay, Case
from ledger import verify


class TestClosing(unittest.TestCase):
    def test_inequalities(self):
        z = signs(
            np.ones(6),
            np.array([2, 0.5, 1, 1, 1, np.nan]),
            np.ones(6),
            np.array([0.5, 2, 1, 0.5, np.nan, 1]),
        )
        np.testing.assert_array_equal(z["ONFH"], [1, -1, -1, -1, -1, 0])
        np.testing.assert_array_equal(z["SLH"], [1, -1, -1, 1, 0, -1])
        np.testing.assert_array_equal(z["BOTH"], [1, -1, -1, 0, 0, 0])

    def test_clock(self):
        begin = date(2026, 3, 7)
        stop = date(2026, 3, 10)
        ny = minutes(begin, stop, "NY")
        est = minutes(begin, stop, "EST")
        np.testing.assert_array_equal(est["trade"] % 1440, [1290] * 3)
        np.testing.assert_array_equal(ny["end"] % 1440, [1320, 1260, 1260])
        np.testing.assert_array_equal(ny["end"] - ny["yesterday"], [1440, 1380, 1440])
        z = np.tile(np.ones(5), (4 * 48, 1))
        z[:, 3] = 1 + np.arange(len(z))
        p = prices(z, ny, 48, 30)
        np.testing.assert_array_equal(p["trade"], 48 + ny["trade"] // 30)
        self.assertEqual(p["yesterday"][0], 44)
        z[43, 4] = 0
        self.assertTrue(np.isnan(prices(z, ny, 48, 30)["yesterday"][0]))

    def test_xnys(self):
        # Thu Thanksgiving, shortened Fri and the weekend must be excluded.
        base, stop = date(2025, 11, 26), date(2025, 12, 2)
        n = W + (stop - base).days * 1440
        x = np.tile(np.ones(9), (n, 1))
        x[:, 3] = np.arange(n) + 1
        b = fixing(x, base, stop)
        np.testing.assert_array_equal(
            b["FIX_PUSH"].tickets[:, 0], [1200, 5 * 1440 + 1200]
        )
        np.testing.assert_array_equal(b["FIX_FADE"].tickets[:, 1], [-1, -1])
        np.testing.assert_array_equal(
            b["FIX_FADE"].tickets[:, 0], [1260, 5 * 1440 + 1260]
        )

    def test_roundtrip(self):
        s = np.tile(np.array([10_000_000] * 4 + [100_000], dtype="i4"), (86400, 1))
        y = np.tile(
            np.array([1000, 1e6, 5, -1, 0, 0, 1010, 990, 1000, 0], dtype="f8"),
            (1440, 1),
        )
        b = ticket(np.array([1290]), np.array([1]), 30)
        for t in (2, 10, 120):
            a = Case(delay=t)
            d, r, f = replay(b, s, y, a, 0, 1)
            verify(d, r, f, a, y, s)
            self.assertEqual(r.entry.iloc[0], 1290 * 60 + t)
            self.assertEqual(r.exit.iloc[0], 1320 * 60 + t)
            self.assertEqual(r.close_request.iloc[0], 1320 * 60 + t)
