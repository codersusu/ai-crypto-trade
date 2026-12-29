"""Visibility at a decision deadline must be independent of ex post revisions."""

import unittest
import pandas as pd
from field import clock_fit
from premium_clock import BLOCK, FIRST, SYMBOLS
from premium_audit import compare, decision, measure


class PremiumTest(unittest.TestCase):
    def setUp(self):
        t = FIRST
        self.sync = clock_fit(
            pd.DataFrame(
                [
                    dict(sent=t - 1500, recv=t - 1300, server=t - 1380),
                    dict(sent=t + 600, recv=t + 620, server=t + 650),
                ]
            )
        )
        bars = [(t - i * BLOCK, "0.001") for i in [3, 2, 1, 0]]
        self.ref = dict(bars=bars)
        self.row = dict(
            boundary=t,
            symbol=SYMBOLS[0],
            offset=100,
            sent=t + 100,
            recv=t + 410,
            status="ok",
            weight=5,
            size=1,
            elapsed=310,
            sha256="0" * 64,
            bars=bars,
        )

    def test_strict_vs_visible(self):
        r = compare(dict(self.row, bars=self.row["bars"][:-1]), self.ref, self.sync)
        self.assertEqual((r["visible"], r["recognized"]), (1, 0))
        self.assertEqual(r["delay"], 430)
        self.assertEqual(r["uncertainty"], 100)
        self.assertEqual(decision([r], 2000, 100)["recognized"], 0)

    def test_clock_and_outbound_reserve(self):
        r = compare(dict(self.row, recv=FIRST + 1470), self.ref, self.sync)
        d = decision([r], 2000, 500)
        self.assertEqual((d["recognized"], d["lower"], d["upper"]), (1, 0, 1))
        self.assertEqual(decision([r], 2000, 520)["recognized"], 0)

    def test_later_revision_cannot_repair_a_signal(self):
        data = self.row["bars"].copy()
        data[2] = (FIRST - BLOCK, "0.003")
        a = compare(dict(self.row, bars=data), self.ref, self.sync)
        b = compare(
            dict(self.row, offset=1000, sent=FIRST + 1000, recv=FIRST + 1890),
            self.ref,
            self.sync,
        )
        self.assertEqual(a["revisions"], 1)
        self.assertAlmostEqual(a["max_error_bp"], 20.0)
        self.assertEqual(b["delay"], 1930)
        self.assertEqual(decision([a, b], 2000, 100)["revised"], 1)
        self.assertEqual(decision([a, b], 2000, 0)["revised"], 0)

    def test_absence_remains_in_denominator(self):
        r = compare(self.row, self.ref, self.sync)
        z = measure([r])
        self.assertEqual(z.n.max(), 140)
        self.assertEqual(z.recognized.max(), 1)
        self.assertTrue(z[z.group == "major"].recognized.eq(0).all())


if __name__ == "__main__":
    unittest.main()
