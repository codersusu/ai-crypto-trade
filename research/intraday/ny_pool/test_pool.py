"""Synthetic order lifecycle tests and high-value invariants. Does not use a network."""

import unittest
from dataclasses import replace

import numpy as np
import pandas as pd

from account import BASE, IDX, Book, compiled
from agg import PP
from base import SRC, N, read
from bbo import limits
from choose import decide, measures
from controls import decisions
from same_side import Slice, daily_path


def market(side=1):
    b = Book.__new__(Book)
    b.n = 1
    b.index = np.array([0], dtype="i8")
    b.days = np.array([0])
    b.run = compiled()
    b.inputs = np.array(
        [[side, 100.0, 1.0, 5.0, 9999.0, 0.0, 1.0, 0.0, 1.0]], dtype="f8"
    )
    b.offsets = np.array([0, 10, 20, 30, 40], dtype="i8")
    b.hours = np.array([0, 9], dtype="i8")
    b.quotes = np.tile([100.0, 100.0, 20000.0], (40, 1))
    b.marks = np.full((108, 2), 100.0)
    b.conflicts = np.zeros(108, dtype="i1")
    b.fund = np.zeros((9, 6))
    return b


class Execution(unittest.TestCase):
    def test_all_candidates_removed(self):
        # Dropping the best three assets in a two-asset pool leaves cash.
        b = market()
        ids = np.array([], dtype=int)
        v, stats = daily_path(b, ids, 8, BASE, {}, 500)
        self.assertEqual(stats.shape, (0, 4))
        b.symbols = np.array(["demo"])
        obs = b.summary(ids, v, "all")
        self.assertEqual((obs["ending"], obs["trades"], obs["dd"]), (1000, 0, 0))

    def test_roundtrip(self):
        for direction in [-1, 1]:
            b = market(direction)
            v = b.path([0], 8)[0]
            self.assertEqual(v[IDX["qty"]], 6)
            self.assertAlmostEqual(v[IDX["net"]], -0.96)
            self.assertAlmostEqual(v[IDX["commission"]], 0.6)
            self.assertAlmostEqual(v[IDX["friction"]], 0.36)

    def test_fees_and_funding(self):
        b = market(-1)
        b.fund[[0, 1, 4, 5]] = np.array([0.01, 17, 100, 0, 0, 1])
        v = b.path([0], 4)[0]
        self.assertEqual(v[IDX["funding"]], 12)
        self.assertEqual(v[IDX["events"]], 2)
        b.inputs[0, 0] = 1.0
        self.assertEqual(b.path([0], 4)[0, IDX["funding"]], -12)

    def test_native_book_quantity_and_retry(self):
        b = market()
        case = replace(BASE, share=0.01, price=4)
        b.quotes[0, 2] = 550
        b.quotes[1] = [99, 4.5, 0]
        b.quotes[30, 2] = 150
        b.quotes[31] = [100, 9, 1400]
        b.quotes[32] = [101, 0, 500]
        b.quotes[33] = [102, 5, 0]
        v = b.path([0], 8, case)[0]
        self.assertEqual(v[IDX["order"]], 5)
        self.assertEqual(v[IDX["qty"]], 4)
        self.assertEqual(v[IDX["gross"]], 10)
        self.assertEqual(v[IDX["wait"]], 2)
        b.quotes[1, 1] = 0
        self.assertEqual(b.path([0], 8, case)[0, IDX["net"]], 0)

    def test_bid_ask_staleness_and_ioc(self):
        v = np.tile([1, 99, 13, 101, 12, 100, 100], (2, 3, 4, 1)).astype(float)
        sign = np.array([[1, -1, 1], [-1, 1, -1]])
        v[0, 0, 1, 3] = 102
        v[0, 1, 1, 1] = 100
        v[0, 1, 1, 2] = 5
        v[0, 2, 1, 5] = 1001
        v[1, 2, 1, 1] = 98
        p, q, stale, worse = limits(v, sign, 500, True)
        np.testing.assert_array_equal(p, [[0, 99, 0], [99, 101, 0]])
        np.testing.assert_array_equal(q, [[0, 5, 0], [13, 12, 0]])
        self.assertEqual(stale.sum(), 1)
        self.assertEqual(worse.sum(), 2)
        p, q, stale, worse = limits(v, sign, 500, False)
        self.assertEqual((stale | worse).sum(), 0)
        self.assertEqual(p[0, 0], 101)

    def test_partial(self):
        b = market()
        b.quotes[1, 2] = 3200.0
        b.quotes[30, 2] = 1800.0
        b.quotes[32, 1] = 110.0
        v = b.path([0], 8)[0]
        self.assertEqual(v[IDX["order"]], 6)
        self.assertEqual(v[IDX["qty"]], 3)
        self.assertEqual(v[IDX["parts"]], 2)
        self.assertEqual(v[IDX["gross"]], 20.0)
        self.assertEqual(v[IDX["wait"]], 1)

    def test_no_fill(self):
        for i in [0, 1]:
            b = market()
            b.quotes[i, 2] = 0.0
            v = b.path([0], 4)[0]
            self.assertGreater(v[IDX["status"]], 0)
            self.assertEqual(v[IDX["after"]], 1000.0)
        b = market()
        b.quotes[10:20, 2] = 0
        with self.assertRaises(RuntimeError):
            b.path([0], 4)

    def test_no_future_cancel(self):
        b = market()
        b.inputs[0, 3] = 500.0
        b.quotes[1, 2] = 1500.0
        v = b.path([0], 4)[0]
        self.assertEqual(v[IDX["qty"]], 1)
        b.quotes[0, 2] = 3100.0
        self.assertEqual(b.path([0], 4)[0, IDX["qty"]], 0)

    def test_terminal_and_insolvency(self):
        b = market(-1)
        b.inputs[0, 4:6] = [90.0, 50.0]
        v = b.path([0], 8)[0]
        self.assertEqual(v[IDX["forced"]], 1)
        self.assertEqual(v[IDX["penalty"]], 15)
        self.assertEqual(v[IDX["gross"]], 300.0)
        self.assertEqual(v[IDX["end_min"]], 90)
        self.assertEqual(
            b.path([0], 8, replace(BASE, severe=True))[0, IDX["after"]], 0.0
        )
        b.marks[4, 1] = 300.0
        v = b.path([0], 8)[0]
        self.assertLess(v[IDX["margin"]], 0.0)
        self.assertEqual(v[IDX["after"]], 0.0)
        self.assertEqual(v[IDX["bankrupt"]], 1)

    def test_tape_partial_and_band(self):
        b = market()
        z = np.zeros((288, 3))
        v = b.path([0], 8, tape=(4, 99.0, 1, 108.0), band=z)[0]
        self.assertEqual(v[IDX["gross"]], 12.0)
        self.assertEqual(v[IDX["wait"]], 1)
        self.assertAlmostEqual(z[-1, 0], v[IDX["net"]])
        self.assertAlmostEqual(v[IDX["low"]], 1000 + z[:, 0].min(initial=0.0))
        self.assertAlmostEqual(v[IDX["high"]], 1000 + z[:, 1].max(initial=0.0))

    def test_ordered(self):
        a = np.array(
            [
                (0, 2.0, 999.0),
                (500, 100.0, 120.0),
                (520, 110.0, 140.0),
                (5000, 90.0, 100.0),
            ],
            dtype=PP,
        )
        n, p, tm = Slice(a, 500).take(2, 1.0)
        self.assertEqual((n, p, tm), (2, 104.0, 520))
        self.assertEqual(Slice(a, 5000).take(2, 1.0), (1, 90.0, 5000))
        self.assertEqual(Slice(a, 6000).take(2, 1.0)[0], 0)


class History(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.b = Book()

    def test_selection(self):
        b = self.b
        f, p = decisions(b.x)
        self.assertTrue(np.allclose(f.scale, b.feat.scale, equal_nan=True))
        self.assertTrue(np.array_equal(p, b.picks[p.columns]))
        self.assertEqual(len(b.effective["B2"]), 634)
        self.assertEqual(len(b.oid), 26050)
        self.assertEqual(len(set(b.effective["U36"]) | set(b.effective["B36"])), 2048)
        self.assertEqual(
            set(b.effective["KEEP"]), set(b.effective["B2"]) | set(b.effective["ALT"])
        )
        self.assertEqual(
            set(b.effective["EVENT"]),
            set(b.effective["B2"]) - set(b.effective["QUIET"]),
        )
        self.assertFalse(
            set(b.days[b.effective["ALT"]]) & set(b.days[b.effective["B2"]])
        )

    def test_no_lookahead(self):
        b = self.b
        cut = N * 707
        x = b.x.iloc[:cut].copy()
        y = measures(x)
        p = decide(x, y)
        pd.testing.assert_frame_equal(p, b.picks.iloc[:707])
        old = y.scale.iloc[-N:].copy()
        x.loc[x.index[-N:], "ret"] = 100.0
        pd.testing.assert_series_equal(old, measures(x).scale.iloc[-N:])

    def test_history_age(self):
        x = pd.DataFrame(
            dict(
                oid=np.arange(65) * 36,
                symbol="ABC",
                ret=0.01,
                bars=35,
                amount=10.0,
                flow=1.0,
                prev_rate=0.0,
            )
        )
        x.loc[20:40, "bars"] = 0
        valid = x[x.bars.eq(35)]
        self.assertTrue(np.isnan(decisions_partial(valid, 41)))
        self.assertAlmostEqual(decisions_partial(valid, 61), 0.01)

    def test_frozen(self):
        b = self.b
        prior = read("baseline", SRC)
        for h in (4, 7, 8):
            ids = b.effective["B2"]
            a = b.path(ids, h, replace(BASE, price=2, share=0.01))
            ref = prior[(prior.period == "all") & (prior.hours == h)]
            np.testing.assert_allclose(
                a[:, IDX["after"]], ref.after.to_numpy(), rtol=0, atol=1.0e-7
            )

    def test_side_tape(self):
        b = self.b
        for k in ("B2", "B36", "U36", "ALT", "C36"):
            ids = b.effective[k]
            v = b.path(ids, 8)
            self.assertTrue((v[:, IDX["end_min"]] < 1380).all())
            self.assertAlmostEqual(
                v[:, IDX["after"]][-1], 1000 * np.exp(b.daily(ids, v).sum()), 6
            )


def decisions_partial(x, j):
    # Reconstruct a full cross section for the sparse calendar test.
    z = pd.DataFrame(
        dict(
            oid=np.arange(65 * N),
            symbol=[f"dummy{n}" for n in range(65 * N)],
            ret=np.nan,
            bars=0,
            amount=1.0,
            flow=1.0,
            prev_rate=0.0,
        )
    )
    z.loc[x.oid, x.columns] = x.to_numpy()
    return measures(z).scale.iloc[j * N]


if __name__ == "__main__":
    unittest.main()
