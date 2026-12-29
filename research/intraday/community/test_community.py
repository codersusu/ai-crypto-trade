"""Synthetic fixtures with exact fills, UTC boundaries and deliberately adverse paths."""

import unittest
from datetime import date
import numpy as np
import pandas as pd

from bars import ema, prev_cross
from execution import Case, DAY, replay, floors
from ledger import verify
from public_data import D0, WARM
from recipes import (
    Signals,
    area,
    new_york,
    slower_at_close,
    strength,
    trend_strength,
    true_range,
    smoothed,
    utline,
)
from tape import compress, restore

try:
    import talib
except ImportError:
    talib = None


class TestExecution(unittest.TestCase):
    def setUp(self):
        self.b = np.tile(
            np.array([10_000_000] * 4 + [100_000], dtype="i4"), (2 * DAY, 1)
        )
        self.y = np.tile(
            np.array([1000, 1e6, 5, -1, 0, 0, 1010, 990, 1000, 0], dtype="f8"),
            (2880, 1),
        )
        self.e = [0, 1, 0, 0, 0, 0, 0]
        self.z = Case(0, 0)

    def simulate(self, orders=None, case=None, exits=(), hold=False):
        if orders is None:
            orders = [self.e]
        if case is None:
            case = self.z
        f = np.asarray(exits, dtype="i4")
        b = Signals(np.asarray(orders, dtype="f8").reshape(-1, 7), f, f)
        d, r, x = replay(b, self.b, self.y, case, 0, 2, hold=hold)
        verify(d, r, x, case, self.y, self.b)
        return d, r, x

    def test_constant_cost(self):
        d, r, x = self.simulate(case=Case())
        self.assertAlmostEqual(d.nav.iloc[-1], 999.70)
        self.assertEqual(list(x.second), [2, 14402])
        self.assertAlmostEqual(r.cost.iloc[0], 0.05)
        self.assertAlmostEqual(r.fee.iloc[0], 0.25)
        self.assertEqual(r.reason.iloc[0], 1)

    def test_waiting_can_help_or_hurt(self):
        self.b[2, :4] = 10_500_000
        _, r, _ = self.simulate()
        _, later, _ = self.simulate(case=Case(0, 0, 10))
        self.assertAlmostEqual(r.after.iloc[0], 987.5)
        self.assertAlmostEqual(later.after.iloc[0], 1000.0)
        self.b[2, :4] = 9_500_000
        _, r, _ = self.simulate()
        self.assertAlmostEqual(r.after.iloc[0], 1012.5)

    def test_barriers_do_not_fill_at_stop(self):
        self.e[2:4] = [990, 1010]
        self.b[10, 1:3] = [10_200_000, 9_800_000]
        self.b[13, :4] = 9_600_000
        d, r, x = self.simulate()
        self.assertEqual(list(x.second), [2, 13])
        self.assertEqual(r.exit_px.iloc[0], 960)
        self.assertEqual(r.reason.iloc[0], 3)
        self.assertEqual(d.barrier_conflicts.sum(), 1)

    def test_entry_outside_bracket_not_deleted(self):
        self.e[2:4] = [990, 1010]
        self.b[2, :4] = 9_800_000
        _, r, x = self.simulate()
        self.assertEqual(list(x.second), [2, 5])
        self.assertEqual(r.reason.iloc[0], 7)

    def test_sequential_partial_and_protect(self):
        self.e[2:] = [990, 0, 0, 2, 1]
        self.b[8:12, :4] = 10_110_000
        self.b[12:, :4] = 9_990_000
        d, r, x = self.simulate()
        self.assertEqual(list(x.lots), [250, -125, -125])
        self.assertEqual(list(x.second), [2, 11, 15])
        self.assertEqual(r.reason.iloc[0], 3)
        self.assertAlmostEqual(d.nav.iloc[-1], 1001.25)

    def test_one_lot_partial(self):
        self.y[0, 1] = 1500
        self.y[0, 2] = 1
        self.e[2:] = [990, 0, 0, 2, 1]
        self.b[8:12, :4] = 10_110_000
        self.b[12:, :4] = 9_990_000
        _, r, x = self.simulate()
        self.assertEqual(list(x.lots), [1, -1])
        self.assertEqual(r.reason.iloc[0], 3)
        self.assertEqual(r.first_partial.iloc[0], -1)

    def test_short_funding_midnight(self):
        self.e[:2] = [1437, -1]
        self.y[1440, 3:6] = [DAY, 0.01, 1000]
        self.y[1439, 8] = 1010
        d, r, x = self.simulate(exits=[1440])
        self.assertEqual(list(x.second), [DAY - 178, DAY + 2])
        self.assertAlmostEqual(d.nav.iloc[0], 997.5)
        self.assertAlmostEqual(d.nav.iloc[1], 1002.5)
        self.assertEqual(r.reason.iloc[0], 2)

    def test_collisions(self):
        self.y[0, 3:6] = [2, 0.01, 1000]
        self.y[240, 3:6] = [14402, 0.02, 1000]
        d, r, _ = self.simulate()
        self.assertEqual(r.settlements.iloc[0], 1)
        self.assertAlmostEqual(d.nav.iloc[-1], 995.0)

    def test_exit_retry(self):
        self.b[2, 4] = 15000
        self.b[14402, 4] = 10000
        self.b[14403, :] = 0
        d, r, x = self.simulate()
        self.assertEqual(list(x.lots), [150, -100, -50])
        self.assertEqual(list(x.second), [2, 14402, 14404])
        self.assertEqual(r.exit_wait.iloc[0], 2)
        self.assertEqual(d.partial.sum(), 1)

    def test_signal_while_pending(self):
        self.b[120, :] = 0
        d, r, x = self.simulate(
            orders=[self.e, [1, 1, 0, 0, 0, 0, 0]], case=Case(delay=120)
        )
        self.assertEqual(len(r), 0)
        self.assertEqual(d.no_tape.sum(), 1)
        self.assertEqual(d.overlap.sum(), 1)

    def test_reject_small(self):
        self.y[0, 2] = 300
        d, r, _ = self.simulate()
        self.assertEqual(len(r), 0)
        self.assertEqual(d.too_small.sum(), 1)
        f = floors("BTCUSDT", 2120)
        for day, want in [("2023-10-31", 5), ("2023-11-02", 100), ("2026-04-15", 50)]:
            self.assertEqual(f[(date.fromisoformat(day) - D0).days * 1440], want)

    def test_period_limit(self):
        d, r, x = self.simulate(hold=True)
        self.assertEqual(x.second.iloc[-1], 2 * DAY - 300)
        self.assertEqual(r.reason.iloc[0], 6)
        self.assertEqual(d.open.iloc[-1], 0)

    def test_no_fake_fill(self):
        self.b[2, :] = 0
        d, r, x = self.simulate(case=Case(cap=False))
        self.assertEqual(len(x), 0)
        self.assertEqual(d.no_tape.sum(), 1)


class TestFeatures(unittest.TestCase):
    def test_slow_closed(self):
        v = slower_at_close(pd.Series([7, 5]), 3)
        np.testing.assert_allclose(v, [np.nan, np.nan, 7, 7, 7, 5])

    def test_profile(self):
        self.assertEqual(area(np.array([2, 4, 2, 2]), 100, 104), (101, 103))
        self.assertEqual(area(np.array([1, 4, 2, 3]), 100, 104), (101, 103))

    def test_cross(self):
        c = pd.Series([1.0, 2.0, 2.0, 3.0, 1.0])
        self.assertEqual(prev_cross(c, 2).tolist(), [False, False, False, True, False])
        self.assertEqual(
            prev_cross(c, 2, False).tolist(), [False, False, False, False, True]
        )
        self.assertEqual(
            utline(
                pd.Series([100.0, 102.0, 99.0, 98.0]), pd.Series([2.0] * 4)
            ).tolist(),
            [0.0, 100.0, 101.0, 100.0],
        )

    def test_utc_open(self):
        n = (date(2021, 3, 17) - WARM).days * 96
        b = pd.DataFrame(
            np.tile([100.0, 110.0, 90.0, 99.0, 1.0], (n, 1)),
            columns="open high low close volume".split(),
        )
        for day, h in [(12, 14), (13, 14), (15, 13)]:
            idx = (date(2021, 3, day) - WARM).days * 96 + 4 * h + 2
            b.loc[idx + 1, "close"] = 112
            b.loc[idx + 1, "high"] = 113
            b.loc[idx + 9, "close"] = 112
            b.loc[idx + 9, "high"] = 113
        r = new_york(b)
        expect = [
            (date(2021, 3, d) - D0).days * 1440 + h * 60
            for d, h in [(12, 15), (15, 14)]
        ]
        self.assertEqual(r.tickets[:, 0].tolist(), expect)

    def test_codec(self):
        x = np.tile(
            np.array([123400, 124000, 123000, 123800, 1561], dtype="i4"), (DAY, 1)
        )
        x[:30] = 0
        x[150:198] = 0
        x[-1] = 0
        np.testing.assert_array_equal(x, restore(compress(x)))

    @unittest.skipUnless(talib is not None, "optional reference implementation")
    def test_indicator_golden(self):
        g = np.random.default_rng(20261229)
        c = 100 + g.normal(size=3000).cumsum() * 0.05
        h = c + g.uniform(0, 1, len(c))
        low = c - g.uniform(0, 1, len(c))
        b = pd.DataFrame(dict(close=c, high=h, low=low))
        for a, v in [
            (ema(b.close, 34), talib.EMA(c, 34)),
            (smoothed(true_range(b), 14), talib.ATR(h, low, c, 14)),
            (trend_strength(b), talib.ADX(h, low, c, 14)),
            (strength(b.close, 2), talib.RSI(c, 2)),
            (strength(b.close, 14), talib.RSI(c, 14)),
        ]:
            np.testing.assert_allclose(a[1000:], v[1000:], rtol=1e-10, atol=1e-9)


if __name__ == "__main__":
    unittest.main()
