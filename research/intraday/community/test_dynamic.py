from __future__ import annotations

import unittest
import numpy as np
from dynamic import Wallet, crossing, pair, program, valuation


def prices(n=1440):
    return np.tile([100.0, 100.0, 100.0, 100.0, 10000.0, 1e6], (n, 1))


class DynamicGridTest(unittest.TestCase):
    def test_equal_or_just_beyond(self):
        x = prices()
        orders = ((100, 99.0), (-100, 101.0))
        x[0, 2] = 99.0
        x[1, 1:3] = [101.5, 98.8]
        x[2, 1:3] = [98.0, 97.0]
        self.assertEqual(crossing(x, 0, 9, 0.001, orders, False), (1, 100, 99.0, 1))
        self.assertEqual(crossing(x, 0, 9, 0.001, orders, True), (2, 100, 99.0, 0))
        x[1, 5] = 10.0
        self.assertEqual(crossing(x, 0, 9, 0.001, orders, False)[0], 2)

    def test_reserve_and_basis(self):
        w = Wallet(0.001)
        w.fill(5, 1000, 120, 120, 0.001, "init", 0)
        w.fill(7, 1000, 90, 90, 0.001, "rest", -1)
        w.fill(9, -500, 110, 110, 0.001, "rest", 0)
        self.assertAlmostEqual(w.retained, 0.5 * (110 * 0.999 - 90 * 1.001))
        w.reset(True)
        self.assertEqual(w.active, 0)
        self.assertEqual(w.reserve, 1500)
        self.assertEqual(w.retained, 0.0)
        w.fill(11, 800, 97, 97, 0.001, "init", 0)
        w.fill(301, -2300, 103, 103, 0.001, "liquidate", 0, final=True)
        self.assertFalse(w.stack)
        self.assertAlmostEqual(sum(e["pnl"] for e in w.events), w.cash - 1000.0)
        self.assertAlmostEqual(
            sum(e["within4"] for e in w.events), 0.5 * (110 * 0.999 - 90 * 1.001)
        )

    def test_downside_is_not_a_free_restart(self):
        x = prices()
        x[3:, :4] = 60.0
        w, meta = program("BTCUSDT", x, "DGT", "standard", 0, len(x))
        self.assertEqual(meta["bottoms"], 1)
        self.assertEqual(meta["tops"], 0)
        self.assertTrue(meta["halted"])
        self.assertEqual(sum(e["start"] for e in w.events), 1)
        self.assertLess(w.cash, 800.0)
        self.assertTrue(
            all(b["minute"] - a["minute"] >= 2 for a, b in zip(w.events, w.events[1:]))
        )
        res, c = valuation(w, x, 0, len(x), x[:, 3], x[:, 2])
        self.assertAlmostEqual(w.cash, c[-1])
        self.assertGreater(res["frozen_minutes"], 1200)
        self.assertAlmostEqual(res["other"] + res["within4"], w.cash - 1000.0)

    def test_upper_restarts(self):
        x = prices()
        x[3:, :4] = 150.0
        w, meta = program("ETHUSDT", x, "DGT", "standard", 0, len(x))
        self.assertEqual(meta["tops"], 1)
        self.assertEqual(sum(e["start"] for e in w.events), 2)
        self.assertGreater(w.cash, 1000.0)
        self.assertEqual(w.reserve, 0)
        self.assertEqual(w.active, 0)

    def test_minimum_and_tick(self):
        w = Wallet(0.001)
        w.fill(2, 5000, 100, 100, 0, "init", 0)
        a, b = pair(w, 100, 0, 1.05, 0.001)
        self.assertAlmostEqual(a[1], 95.23)
        self.assertAlmostEqual(b[1], 105.0)
        w.active = 108
        self.assertEqual(pair(w, 100, 0, 1.05, 0.001), ())

    def test_flat(self):
        x = prices()
        for rule in ("HOLD50", "HOLD100", "DGT_FAST", "DGT"):
            w, meta = program("BTCUSDT", x, rule, "zero", 0, len(x))
            self.assertEqual(len(w.events), 2)
            self.assertAlmostEqual(w.cash, 1000.0)
            self.assertEqual(meta["dust"], 0)
            res, _ = valuation(w, x, 0, len(x), x[:, 3], x[:, 2])
            self.assertAlmostEqual(res["dd"], 0.0)
