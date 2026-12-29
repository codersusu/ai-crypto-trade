"""Deterministic queue, penetration, retry and inventory boundary fixtures."""

from __future__ import annotations

import unittest
import numpy as np
from grid_model import simulate, reconcile, QuoteCase, DAY


def arrays():
    a = np.empty((DAY, 5), "i4")
    a[:] = [1000000] * 4 + [50000]
    y = np.zeros((1440, 10))
    y[:, :4] = [100, 1e6, 5, -1]
    y[:, 6:9] = [110, 90, 100]
    return a, y


def set_price(a, i, price):
    a[i, :4] = (
        np.rint(price * 1e4).astype("i4")
        if isinstance(price, np.ndarray)
        else round(price * 1e4)
    )


def run(a, y, mode="GRID", **kw):
    cfg = QuoteCase(**kw)
    d, f = simulate(a, y, cfg, mode, 0, 1, 0.01)
    reconcile(a, y, d, f, cfg, mode)
    return d.iloc[0], f


class GridTests(unittest.TestCase):
    def test_strict_touch(self):
        a, y = arrays()
        set_price(a, 9, 99.50)
        set_price(a, 10, np.array([99.50, 99.51, 99.45, 99.49]))
        d, f = run(a, y)
        self.assertEqual(len(f), 0)
        self.assertGreaterEqual(d.strict_miss, 2)
        d, f = run(a, y, any_print=True)
        self.assertEqual(f.second.iloc[0], 10)
        self.assertEqual(d.cross, 1)

    def test_arrival_rejects(self):
        a, y = arrays()
        set_price(a, slice(1, 8), 99.30)
        d, f = run(a, y)
        self.assertEqual(d.entries, 0)
        self.assertEqual(d.reject, 1)
        self.assertEqual(d.nav, 1000)

    def test_center_target_armed_after_latency(self):
        a, y = arrays()
        set_price(a, slice(4, 8), 99.4)
        set_price(a, 5, 100.2)  # too soon after the first fill
        set_price(a, 8, 100.3)
        d, f = run(a, y)
        self.assertEqual(list(f.second), [4, 8])
        self.assertEqual(list(f.raw), [99.5, 100.0])
        self.assertEqual(list(f.submit), [2, 7])
        self.assertGreater(d.nav, 1000.0)
        self.assertAlmostEqual(d.passive_pnl, f.units.iloc[0] * 0.001 * 0.50)
        self.assertEqual(d.paired, 1)

    def test_cancel_race_and_chase(self):
        a, y = arrays()
        set_price(a, 9, 100.7)
        set_price(a, 10, 99.4)
        d, f = run(a, y)
        self.assertEqual(d.cancel_risk, 1)
        self.assertEqual(d.cross, 1)
        self.assertEqual(list(f.why), [0, 3])
        self.assertGreater(d.impact, 0)
        self.assertGreater(f.px.iloc[1], f.raw.iloc[1])

    def test_inventory_costs_and_missing_exit(self):
        a, y = arrays()
        set_price(a, slice(10, 14410), 98.0)
        a[14402:14405] = 0
        a[14405, 4] = 4000
        y[240, 3:6] = [14400, 0.001, 99.0]
        d, f = run(a, y)
        self.assertEqual(list(f.second), [10, 14405, 14406])
        self.assertEqual(d.settlements, 1)
        self.assertLess(d.funding, 0)
        self.assertEqual(d.forced, 1)
        self.assertLess(d.nav, 1000.0)
        self.assertEqual(d.partial, 1)
        self.assertLess(d.force_pnl, 0)
        self.assertEqual(d.inventory, 0)

    def test_partial_entry_and_too_small(self):
        a, y = arrays()
        set_price(a, 9, 99.0)
        a[9, 4] = 100
        d, f = run(a, y)
        self.assertEqual(f.units.iloc[0], 10)
        self.assertEqual(d.submin, 1)
        y[:, 2] = 251
        d, _ = run(a, y)
        self.assertEqual(d.entries, 0)

    def test_pmm_cancels_and_requotes_with_only_exit_side(self):
        a, y = arrays()
        set_price(a, slice(29, 35), 99.8)
        set_price(a, 36, 100.4)
        d, f = run(a, y, "PMM")
        self.assertEqual(list(f.order), [15, 30])
        self.assertEqual(list(f.submit), [17, 32])
        self.assertEqual(list(f.why), [0, 1])
        self.assertLess(f.units.iloc[1], 0)
        self.assertEqual(d.paired, 1)
        self.assertLess(d.nav, 1000.0)  # a completed maker cycle can still lose

    def test_incomplete_terminal_inventory(self):
        a, y = arrays()
        set_price(a, DAY - 100, 99.0)
        a[DAY - 99 :] = 0
        d, f = run(a, y)
        self.assertEqual(len(f), 1)
        self.assertGreater(d.inventory, 0)
        self.assertEqual(d.flat, 0)
        self.assertNotEqual(d.carry, 0)


if __name__ == "__main__":
    unittest.main()
