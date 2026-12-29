"""Causality, return units, signal timing and cash checks for the clock tests."""

from datetime import date
import unittest
import numpy as np
import pandas as pd

from clock_models import indicators, inputs, walk, lagged, LAGS
from clock_short import fills, paper
from clock_replay import tickets, settings, replay
from execution import replay as original, Case, DAY
from ledger import verify

try:
    import talib
except ImportError:
    talib = None


class TestClock(unittest.TestCase):
    def test_constant_forecast_has_no_identifiable_slope(self):
        y = np.arange(-8, 9, dtype=float)
        with np.errstate(divide="raise", invalid="raise"):
            for intercept in (0.0, -0.1, 0.3):
                result = paper(y, np.full_like(y, intercept))
                self.assertTrue(np.isnan(result["slope"]))
                self.assertTrue(np.isfinite(result["r2"]))
            self.assertAlmostEqual(paper(y, y / 2)["slope"], 2)

    def setUp(self):
        self.rng = np.random.default_rng(42)
        self.s = np.tile(
            np.array([10_000_000] * 4 + [100_000], dtype="i4"), (2 * DAY, 1)
        )
        self.y = np.tile(
            np.array([1000, 1e6, 5, -1, 0, 0, 1010, 990, 1000, 0], dtype="f8"),
            (2880, 1),
        )

    def test_paper(self):
        target = np.array([1.0, -2.0, 0.0, np.nan])
        d = paper(target, np.array([1.0, 1.0, -1.0, 2.0]))
        self.assertAlmostEqual(d["gross_bp"], -1 / 3)
        self.assertAlmostEqual(d["hit"], 1 / 3)
        self.assertAlmostEqual(d["hit_nonzero"], 0.5)
        self.assertAlmostEqual(d["r2"], 1 - 10 / 5)
        self.assertEqual(d["observations"], 3)

    def test_windows(self):
        w = np.full((120, 3, 7), 100.0)
        w[:, :, 5] = 75
        w[0, 2, 3] = 99.0
        w[1, 2, 3] = 0.0
        w[2, 0, 3] = 101.0
        w[3, 0, 3] = 0.0
        w[1, 1, 5] = 25
        x = np.tile([1.0, 1.5, 0.9, 1.2, 2, 2, 2, 0.5, 0.5], (len(w) * 15, 1))
        r, f, z = inputs(x, w)
        self.assertTrue(np.isnan(r[[0, 2, 3]]).all())
        self.assertAlmostEqual(r[1], 1e4 * np.log(100 / 99))
        np.testing.assert_array_equal(f[1], [0.5, -0.5, -0.5])
        self.assertEqual(z.shape, (120, 28))
        a = np.arange(100.0)
        np.testing.assert_array_equal(lagged(a, z[:100])[25, :LAGS], a[24:12:-1])

    def test_indicators(self):
        c = 100 + self.rng.normal(size=300).cumsum()
        b = pd.DataFrame(
            dict(close=c, high=c + 1, low=c - 2, volume=self.rng.uniform(4, 6, len(c)))
        )
        z = indicators(b)
        self.assertEqual(z.shape, (300, 28))
        self.assertAlmostEqual(z.iloc[200].p4, c[198] / c[195:199].mean() - 1)
        if talib is not None:
            np.testing.assert_allclose(
                z.rsi[2:], talib.RSI(c, 24)[:-2] / 100, atol=1e-10
            )
            np.testing.assert_allclose(
                z.cci[2:], talib.CCI(c + 1, c - 2, c, 24)[:-2], atol=1e-9
            )
        b.loc[199:, "close"] += 1
        pd.testing.assert_frame_equal(z[:201], indicators(b)[:201])

    def test_walk(self):
        start, stop = date(2025, 1, 1), date(2025, 8, 1)
        n = (stop - start).days * 96
        cut = (date(2025, 7, 1) - start).days * 96 + 500
        f = self.rng.uniform(-1, 1, (n, 3))
        x = self.rng.normal(size=(n, 28))
        r = self.rng.normal(size=n) + x[:, 0] * 0.1
        a, b, c, z = walk(r, f, x, start, stop)
        f[cut:, 0] *= -1
        r[cut:] += 2
        q, h, g, y = walk(r, f, x, start, stop)
        pd.testing.assert_frame_equal(z, y)
        np.testing.assert_allclose(a[: cut + 1], q[: cut + 1])
        np.testing.assert_allclose(b[:cut], h[:cut])
        np.testing.assert_array_equal(c[:cut], g[:cut])
        self.assertAlmostEqual(h[cut, 5] - b[cut, 5], 2 * f[cut, 0])
        self.assertEqual(z.month.iloc[0], "2025-07")
        self.assertAlmostEqual(h[cut, 3:].sum() + z.flow_mean.iloc[0], f[cut, 0])

    def test_short(self):
        t = np.array([15, 30])
        self.y[15, 1] = 1.0
        self.s[912, 4] = 10_000
        self.s[913, 4] = 0
        self.s[914, :4] = 10_100_000
        self.s[1802, 4] = 10_000
        z = fills(self.s, self.y, t, np.array([1.0, -1.0]), 2)
        self.assertEqual(z.filled.sum(), 2)
        self.assertEqual(z.partial.sum(), 1)
        self.assertEqual(z.wait.sum(), 2)
        self.assertAlmostEqual(z.gross.iloc[0], 1.5)
        self.assertAlmostEqual(z.net.iloc[1], -0.12)
        self.assertAlmostEqual(z.qty.iloc[0], 0.25)
        self.assertEqual(z.raw.sum(), 0.0)

    def test_replay(self):
        book = tickets(np.array([0, 15, 300]), np.array([1, -1, -1]), "FLOW10")
        self.s[7 * 60, :4] = 11_000_000
        cfg = Case()
        results = replay(book, self.s, self.y, cfg, 0, 2)
        for a, b in zip(
            results, original(book, self.s, self.y, cfg, 0, 2), strict=True
        ):
            pd.testing.assert_frame_equal(a, b, check_exact=True)
        for name in ("FLOW10", "FLOW60", "CLOCK05"):
            book = tickets(np.array([0, 15, 300]), np.array([1, -1, -1]), name)
            for tag, case in settings(name).items():
                d, r, f = replay(book, self.s, self.y, case, 0, 2)
                verify(d, r, f, case, self.y, self.s)
                self.assertEqual(len(r), 2)
                self.assertEqual(
                    r.entry.iloc[0], case.delay + (300 if name == "CLOCK05" else 0)
                )
                self.assertEqual(d.overlap.sum(), 1)
                self.assertTrue(np.all(r.exit - r.entry == 14400))
                if tag == "standard":
                    self.assertAlmostEqual(d.nav.iloc[-1], 999.4012)
                if name == "FLOW60":
                    self.assertGreaterEqual(case.delay, 62)
