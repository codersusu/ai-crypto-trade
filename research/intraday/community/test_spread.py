from __future__ import annotations

import unittest
import numpy as np
import pandas as pd
from spread_audit import report
from spread_model import Case, audit, replay, size
from spread_signals import Leg, Decisions, generate, ols, W, dual, relative


def mock(c, p):
    n = 2 * 1440
    return Leg(
        c,
        0.001,
        np.array([5.0, 5.0]),
        np.full(n, p),
        np.full(n + W, p),
        np.full(n + W, 1.0e6),
        np.full(n, p * 1.01),
        np.full(n, p * 0.99),
        np.full(n, p),
        np.array([], dtype=int),
        np.zeros(0),
        np.zeros(1),
        np.array([], dtype=bool),
        np.zeros(0),
        {},
    )


class Spread(unittest.TestCase):
    def setUp(self):
        self.a = mock("BTC", 1000.0)
        self.b = mock("ETH", 100.0)
        self.empty = np.zeros(0, dtype=int)
        self.t = Decisions(np.array([60]), np.array([1]), self.empty, self.empty)

    def simulate(self, case=Case()):
        r, f, balance = replay(self.a, self.b, self.t, case, 0, 2)
        nav, active, summary = audit(self.a, self.b, r, f, case, 0, 2)
        self.assertAlmostEqual(nav[-1], balance["final"])
        self.assertAlmostEqual(
            1000
            + summary["price"]
            + summary["funding"]
            - summary["fee"]
            - summary["execution"],
            nav[-1],
        )
        return r, f, nav, summary

    def test_round_trip_cost(self):
        r, f, nav, s = self.simulate()
        self.assertAlmostEqual(nav[-1], 999.4)
        self.assertEqual(len(f), 2)
        self.assertEqual(s["legs"], 4)
        self.assertAlmostEqual(s["execution"], 0.1)
        self.assertEqual(r.reason[0], "time")

    def test_missing_leg(self):
        self.b.opened[61] = np.nan
        self.a.opened[62] = 900.0
        r, f, nav, s = self.simulate()
        self.assertTrue(r.single[0])
        self.assertTrue(r.failed[0])
        self.assertEqual(r.exit[0], 62)
        self.assertEqual(r.minutes_unpaired[0], 1)
        self.assertEqual(s["legs"], 2)
        self.assertAlmostEqual(s["price"], -25.0)

    def test_partial_and_retry(self):
        self.a.turnover[W + 61] = 10000.0
        self.b.turnover[W + 61] = 10000.0
        self.b.turnover[W + 301 : W + 304] = 0.0
        r, f, nav, s = self.simulate()
        self.assertEqual(r.qty_a[0], 100)
        self.assertEqual(r.qty_b[0], 1000)
        self.assertTrue(r.partial[0])
        self.assertFalse(r.failed[0])
        self.assertEqual(r.wait[0], 3)
        self.assertEqual(r.minutes_unpaired[0], 3)
        self.assertAlmostEqual(nav[-1], 999.76)

    def test_different_fraction(self):
        self.b.turnover[W + 61] = 16000.0
        r, f, nav, s = self.simulate()
        self.assertTrue(r.failed[0])
        self.assertFalse(r.single[0])
        self.assertEqual(r.exit[0], 62)

    def test_tied_payment(self):
        a = self.a
        a.minute = np.array([61, 301])
        a.coupon = np.array([9.0, 2.0])
        a.proxy = np.array([True, False])
        a.prefix = np.array([0.0, 9.0, 11.0])
        r, f, nav, s = self.simulate()
        self.assertEqual(s["settlements"], 1)
        self.assertEqual(s["collisions"], 2)
        self.assertAlmostEqual(nav[-1], 998.9)

    def test_positions_overnight(self):
        self.t.clock[0] = 1410
        self.a.mark[1439] = 1100.0
        r, f, nav, s = self.simulate()
        self.assertAlmostEqual(nav[0], 1024.7)
        self.assertAlmostEqual(nav[-1], 999.4)

    def test_dont_size_from_arrival(self):
        self.a.turnover[W + 61] = 25.0
        self.b.opened[61] = 180.0
        self.assertEqual(size(self.a, self.b, 60, 1000.0), (250, 2500))
        self.a.turnover[W + 59] = 1000.0
        self.assertEqual(size(self.a, self.b, 60, 1000.0), (0, 0))
        r, f, nav, s = self.simulate()
        self.assertEqual(len(f), 0)
        self.assertEqual(len(r), 0)
        self.assertEqual(nav[-1], 1000.0)

    def test_sign_exit_and_overlap(self):
        self.t = Decisions(
            np.array([60, 120]), np.array([-1, 1]), self.empty, np.array([120])
        )
        self.b.opened[121] = 105.0
        r, f, nav, s = self.simulate()
        self.assertEqual(len(r), 1)
        self.assertEqual(r.exit[0], 121)
        self.assertEqual(r.reason[0], "signal")
        self.assertAlmostEqual(s["price"], 12.5)

    def test_fit_does_not_use_test(self):
        b = 100 + np.arange(65)
        a = b * 1.4 + np.sin(b)
        x = ols(a, b)
        h = np.linalg.lstsq(b[:60, None], a[:60], rcond=None)[0][0]
        u = a[:60] - h * b[:60]
        self.assertAlmostEqual(x[60], (a[60] - h * b[60] - u.mean()) / u.std(ddof=1))
        a[61:] += 1000
        self.assertAlmostEqual(ols(a, b)[60], x[60])

    def test_clock_warmup_and_missing(self):
        rng = np.random.default_rng(20261229)
        a, b = [
            100 * np.exp(np.cumsum(rng.normal(0, 0.0001, W + 2880))) for _ in range(2)
        ]
        a[W + 1100 : W + 1200] = np.nan
        for label in ("OLS60", "LOG2", "LOG2_FREE", "DIVERGE"):
            full = generate(a, b, label)
            train = generate(a[:-1440], b[:-1440], label)
            for attr in ("clock", "close_long", "close_short"):
                arr = getattr(full, attr)
                np.testing.assert_array_equal(arr[arr < 1440], getattr(train, attr))
                self.assertFalse(((arr >= 1140) & (arr <= 1200)).any())

    def test_dual_and_relative(self):
        rng = np.random.default_rng(42)
        a, b = [100 * np.exp(np.cumsum(rng.normal(0, 0.002, 200))) for _ in range(2)]
        x, y, c = dual(a, b)
        a[-1] *= 10
        x1, y1, c1 = dual(a, b)
        self.assertAlmostEqual(c[-1], c1[-1])
        self.assertNotEqual(y[-1], y1[-1])
        self.assertNotEqual(x[-1], x1[-1])
        z, d = relative(a, b)
        self.assertEqual(np.isfinite(z).sum(), 129)
        self.assertGreater(z[-1], 3.89)
        self.assertGreater(d[-1], 0.035)

    def test_label_mismatch(self):
        ix = pd.date_range("2020-01-01", periods=121)
        a = pd.Series(np.arange(121) + 100, index=ix, name="BTC")
        b = pd.Series(np.arange(121) + 110, index=ix + pd.Timedelta(days=1), name="ETH")
        self.assertEqual(report(a, b, "default", False)[1]["mismatched"], 58)
        self.assertEqual(report(a, b, "explicit", True)[1]["mismatched"], 0)
