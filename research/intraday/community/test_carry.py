from __future__ import annotations

import unittest
import numpy as np
from spot_fees import START, END, fee
from carry_market import decision_map, make, old_rate, expiry, schedules, MINUTES
from carry import order_size, orders, reconcile, replay


def fixture(n=1440):
    spot = np.tile([1000.0, 1002.0, 998.0, 1000.0, 2000.0, 2e6], (n, 1))
    perp = spot.copy()
    mark = spot[:, :4].copy()
    pay = np.arange(0, n, 480)
    rate = np.full(len(pay), 0.004)
    return make("ETHUSDT", spot, perp, mark, np.full(n, 5.0), pay, rate, rate * 1000)


class CarryTest(unittest.TestCase):
    def test_dates(self):
        for i, r in [(START - 1, 0.001), (START, 0.0), (END - 1, 0.0), (END, 0.001)]:
            self.assertEqual(fee("BTCUSDT", i), r)
            self.assertEqual(fee("ETHUSDT", i), 0.001)
            self.assertEqual(fee("BTCUSDT", i, False), 0.001)
        month, quarter = schedules()
        self.assertEqual((len(month), len(quarter)), (71, 24))
        self.assertEqual(max(quarter.values()), MINUTES - 15)

    def test_no_future_rates(self):
        m = fixture()
        m.rate[1:] = -0.1
        self.assertEqual(old_rate(m, np.array([485]), 1)[0], 0.004)
        self.assertAlmostEqual(old_rate(m, np.array([486]), 1)[0], -0.1)
        self.assertEqual(list(decision_map(m)["RATE30"][0]), [465])
        self.assertFalse(len(decision_map(m)["PRIOR"][0]))

    def test_hedged(self):
        m = fixture()
        totals, trades, orders_, curve = replay(
            m, decision_map(m), "sample", "RATE30", "standard", (0, 1440)
        )
        self.assertEqual(totals["paired"], 2)
        self.assertEqual(len(orders_), 8)
        self.assertAlmostEqual(totals["funding"], 2.0)
        self.assertAlmostEqual(totals["impact"], 0.2)
        self.assertAlmostEqual(totals["fee_spot"], 1.0)
        self.assertAlmostEqual(totals["fee_perp"], 0.5)
        self.assertAlmostEqual(curve[0], 1000.30)
        self.assertAlmostEqual(totals["cash"], trades[-1]["cash"])

    def test_limits_and_repair(self):
        m = fixture()
        m.perp[0, 3] = 1012.0
        decisions = decision_map(m)
        self.assertTrue(1 in decisions["HBPERP"][0])
        self.assertEqual(expiry("HBPERP", 1, 2, decisions["HBPERP"][1], 1, 1440), 4)
        self.assertEqual(expiry("HBDOC", 1, 2, decisions["HBDOC"][1], 1, 1440), 242)
        r, tr, ev, _ = replay(m, decisions, "sample", "HBPERP", "standard", (0, 1440))
        self.assertEqual(r["unequal"], 1)
        self.assertEqual(r["paired"], 0)
        self.assertEqual([o["minute"] for o in ev], [2, 3])
        self.assertTrue(r["cash"] < 1000)
        self.assertEqual(tr[0]["mismatched"], 1)

    def test_no_liquidity(self):
        m = fixture()
        m.spot[465, 5] = 2.0
        self.assertEqual(order_size(m, 466, 1000), 0)
        m.spot[466, 5] = 6000.0
        m.spot[496:500, 5] = 0
        ev, dust = orders(m, 465, 250, "RATE30", "frictionless", {}, 1440)
        self.assertFalse(dust)
        self.assertEqual(ev[0]["lots"], 60)
        self.assertEqual(ev[-1]["minute"], 500)
        self.assertEqual(sum(r["lots"] for r in ev if r["leg"] == "spot"), 0)
        t = reconcile(m, ev, 1000, np.empty(1440), 0)
        self.assertAlmostEqual(t["funding"], 0.24)
        self.assertAlmostEqual(t["mismatched"], 5)

    def test_paid_before_exit_only(self):
        m = fixture()
        orders_, _ = orders(m, 449, 200, "RATE30", "frictionless", {}, 1440)
        t = reconcile(m, orders_, 1000, np.empty(1440), 0)
        self.assertAlmostEqual(t["funding"], 0.8)
        self.assertEqual(t["collisions"], 1)
        orders_, _ = orders(m, 479, 200, "RATE30", "frictionless", {}, 1440)
        t = reconcile(m, orders_, 1000, np.empty(1440), 0)
        self.assertEqual(t["funding"], 0)

    def test_cannot_use_spot_cushion(self):
        m = fixture()
        m.futures_high[470] = 4100.0
        with self.assertRaises(RuntimeError):
            replay(m, decision_map(m), "sample", "RATE30", "standard", (0, 1440))
