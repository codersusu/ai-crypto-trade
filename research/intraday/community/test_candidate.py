from unittest import TestCase
import numpy as np
from candidate_data import accuracy
from candidate_replay import simulate, MODES
from execution import DAY
from recipes import Signals
from through_data import resting


class Candidate(TestCase):
    def setUp(self):
        self.b = np.tile(np.array([10_000_000] * 4 + [100_000], dtype="i4"), (DAY, 1))
        self.y = np.tile(
            np.array([1000, 1e6, 20, -1, 0, 0, 1010, 990, 1000, 0], dtype="f8"),
            (1440, 1),
        )
        self.raw = resting(self.y[:, 0])
        e = np.empty(0, dtype="i4")
        self.long = Signals(np.array([[120.0, 1, 0, 0, 0, 0, 0]]), e, e)
        self.raw[120, 0, 1:] = [2032, 50_000_000, 8_000_000_000]
        self.b[120 * 60 + 2, 2] = 9_990_000

    def trial(self, mode):
        return simulate(self.long, self.b, self.y, self.raw, mode)

    def test_six_variants(self):
        for mode in MODES:
            d, r, legs, a, _, _ = self.trial(mode)
            self.assertEqual(len(r), 1)
            self.assertAlmostEqual(r.after.iloc[0], d.nav.iloc[-1])
            self.assertEqual(a["fills"], len(legs))
            self.assertEqual(r.entry.iloc[0], 120 * 60 + 2)
            if mode == "signed_ms":
                self.assertEqual(r.lots.iloc[0], 5)
            if mode in ("signed_second", "fees_2_5", "posted"):
                self.assertAlmostEqual(r.entry_px.iloc[0], 999.8)
            if mode == "gross":
                self.assertAlmostEqual(d.nav.iloc[-1], 1000.0)
                self.assertAlmostEqual(r.fee.iloc[0], 0.0)

    def test_extra_fees(self):
        a, b = self.trial("signed_second"), self.trial("fees_2_5")
        self.assertEqual(a[3]["movement_hash"], b[3]["movement_hash"])
        order = b[2]
        self.assertAlmostEqual(order.fee.iloc[0], order.price.iloc[0] * 0.25 * 0.0002)
        self.assertAlmostEqual(order.fee.iloc[-1], order.price.iloc[-1] * 0.25 * 0.0005)
        self.assertAlmostEqual(
            a[1].after.iloc[0] - b[1].after.iloc[0], order.fee.sum() - a[2].fee.sum()
        )

    def test_no_matching_side(self):
        self.raw = resting(self.y[:, 0])
        for mode in ("signed_ms", "signed_second", "fees_2_5"):
            d, r, _, _, _, _ = self.trial(mode)
            self.assertEqual(len(r), 0)
            self.assertEqual(d.nav.iloc[-1], 1000.0)
        self.assertEqual(len(self.trial("posted")[1]), 1)

    def test_bar_precision(self):
        k = np.ones((1440, 9))
        x = k.copy()
        k[1] = np.nan
        x[2, 0] = 2
        x[3, 4] = 0
        x[4, 6] = 5
        row = accuracy(k, x)
        self.assertEqual(
            row,
            dict(
                raw_valid=1439,
                raw_active=1438,
                raw_activity=1,
                raw_diff=2,
                raw_price=1,
                raw_count=1,
            ),
        )
