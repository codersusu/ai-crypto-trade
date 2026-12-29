from unittest import TestCase

import numpy as np
from pandas.testing import assert_frame_equal
from execution import DAY, Case
from ledger import verify
from level_model import replay
from levels import CLOSE, CUTOFF, Events, reference, intraday, evaluate
from promo_model import dated
from recipes import Signals


class TestBreakout(TestCase):
    def setUp(self):
        self.b = np.tile(np.array([1_000_000] * 4 + [100_000], dtype="i4"), (DAY, 1))
        self.raw = np.tile(np.array([100, 110, 90, 100, 100.0]), (5 * 1440, 1))
        self.prior = reference(self.raw)[0]
        self.y = np.tile(
            np.array([100, 1e6, 5, -1, 0, 0, 110, 90, 100, 0], dtype=float), (1440, 1)
        )
        self.rates = np.full(1440, 5.0)
        self.end = np.array([CLOSE], dtype="i4")

    def test_reference_ignores_same_day_high(self):
        self.raw[-1, 1] = 1e6
        self.assertEqual(self.prior, (1000000, 1100000, 900000, 1000000, 100000))
        self.assertEqual(reference(self.raw)[0], self.prior)
        self.raw[0, 1] = 140
        self.assertEqual(reference(self.raw)[0][-1], 400000)
        self.raw[-1440, 4] = 0
        self.assertIsNone(reference(self.raw)[0])

    def test_fast_cross_vanishes(self):
        self.b[101, :4] = 1080000
        x = intraday(self.b, self.prior)
        self.assertEqual(x["DUAL_VN"][:3], (102, 1, 88.0))
        self.assertEqual(x["DUAL_FMZ"][:3], (102, 1, 95.0))
        self.assertNotIn("DUAL_VN", intraday(self.b, self.prior, True))
        self.b[102:120] = 0
        self.assertEqual(intraday(self.b, self.prior, True)["DUAL_VN"][0], 120)
        self.b[200, :4] = 880000
        self.assertEqual(intraday(self.b, self.prior)["DUAL_VN"][:3], (102, 1, 88.0))

    def test_sell_symmetry_and_time(self):
        self.b[21, :4] = 870000
        self.b[CUTOFF - 1, :4] = 870000
        self.assertNotIn("DUAL_VN", intraday(self.b, self.prior))
        self.b[59, :4] = 880000
        self.assertEqual(intraday(self.b, self.prior)["DUAL_VN"][:3], (60, -1, 108.0))

    def test_original_dip_and_early_flat(self):
        self.b[111, :4] = 790000
        self.b[114, :4] = 1210000
        self.b[122, :4] = 1350000
        r = intraday(self.b, self.prior)["RB_FMZ"]
        self.assertEqual(r[:3], (112, 1, 70.0))
        self.assertEqual((r[3][0], r[3][-1]), (116, CLOSE))
        self.b[111, :4] = 690000
        self.assertEqual(intraday(self.b, self.prior)["RB_FMZ"][0], 123)

    def test_same_input_reproduces_minute_replay(self):
        self.b[119, :4] = 1080000
        x, _ = evaluate(self.b, self.raw)
        b = x["DUAL_VN", "second"]
        orig = Signals(
            np.array([[2.0, 1, 88.0, 0, 0, 0, 0]]), self.end // 60, self.end // 60
        )
        d, r, f, c = replay(b, self.b, self.y, Case(), self.rates, 0, 1)
        u = dated(orig, self.b, self.y, Case(), self.rates, 0, 1)
        for actual, ref in zip((d, r.drop(columns="decision"), f), u[:3], strict=True):
            assert_frame_equal(actual, ref, check_exact=True)
        self.assertEqual(c, verify(d, r, f, Case(), self.y, self.b))

    def test_clocks_differ_without_resizing_to_future_volume(self):
        ev = Events(
            np.array([[98.0, 1, 0, 0, 0, 0, 0]]), np.array([134, CLOSE], dtype="i4")
        )
        self.y[2, 1] = 0.0
        for defer, entry in ((False, 100), (True, 122)):
            _, t, _, _ = replay(
                ev, self.b, self.y, Case(), self.rates, 0, 1, defer=defer
            )
            self.assertEqual(
                (t.entry.iat[0], t.exit.iat[0], t.lots.iat[0]), (entry, 136, 2500)
            )

    def test_close_cut(self):
        b = Events(np.array([[float(CUTOFF - 1), -1, 120.0, 0, 0, 0, 0]]), self.end)
        _, t, _, _ = replay(b, self.b, self.y, Case(), self.rates, 0, 1)
        # Last day of the test reserves five minutes to finish forced exits.
        self.assertEqual(t.close_request.iat[0], CLOSE)

    def test_no_signals(self):
        empty = Events(np.empty((0, 7)), np.empty(0, dtype="i4"))
        d, r, _, _ = replay(empty, self.b, self.y, Case(), self.rates, 0, 1)
        self.assertEqual((d.nav.iat[-1], len(r)), (1000.0, 0))

    def test_incomplete_opening_minute(self):
        from level_replay import shifts
        import pandas as pd

        self.b[53, :4] = 1090000
        self.b[54:60] = 0
        self.b[180, :4] = 1090000
        _, coverage = evaluate(self.b, self.raw)
        obs = pd.DataFrame(coverage).assign(date="2025-01-01", symbol="BTCUSDT")
        row = shifts(obs).iloc[0]
        self.assertEqual((row.earlier_minute, row.delay_median), (1, -121.0))
