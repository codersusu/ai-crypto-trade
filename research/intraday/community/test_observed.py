from __future__ import annotations

from types import SimpleNamespace
import unittest
import numpy as np
import pandas as pd

from bars import collapse
from observed_rules import A, NY, M, streams, decisions, signal_difference
from observed_account import Book, Prints, Funding, CASES, simulate
from recipes import W, scalp, extremes


def top(stamps):
    x = {"T": stamps, "u": np.arange(len(stamps)), "recv": stamps}
    for side in ("bid", "ask"):
        for i in range(1, 6):
            x[side + str(i) + "p"] = 1000 + i * (1 if side == "ask" else -1)
            x[side + str(i) + "q"] = 0.2
    return Book(pd.DataFrame(x))


class Observed(unittest.TestCase):
    def setUp(self):
        self.spec = SimpleNamespace(
            step=0.001, minqty=0.001, minnotional=50.0, maxqty=10.0
        )
        self.o = dict(
            decision=A,
            known=A + 1200,
            source=1,
            close=1000.0,
            turn=1.0e6,
            side=1,
            stop=990.0,
            target=1010.0,
            reward=0.0,
            kind=0,
        )
        self.t = Prints(
            A + np.array([1150, 1440, 1880, 2220, 4500]),
            A + np.array([1100, 1200, 1700, 2200, 4300]),
            np.array([989.0, 989.0, 1011.0, 1010.0, 985.0]),
        )
        self.fund = Funding(A + np.array([1300, 1980]), np.array([1.0, 2.0]))
        self.h = top(A + np.arange(100, 5600, 100))
        self.empty = np.zeros(0, dtype="i8")

    def account(self, case="standard"):
        sig = ([self.o], self.empty, self.empty)
        return simulate(
            sig, sig, self.spec, self.h, self.t, self.fund, CASES[case], A + 10000
        )

    def test_fill_depth(self):
        amount, px, j, _ = self.h.take(A + 1400, 250, 0.001, 0.5)
        self.assertEqual(amount, 250)
        self.assertAlmostEqual(px, 1001.8)
        self.assertEqual(self.h.take(A + 1400, -250, 0.001, 0.5, j)[0], 0)
        self.assertEqual(self.h.take(A + 8500, 40, 0.001, 0.5)[0], 0)
        self.assertEqual(self.h.take(A + 1400, -800, 0.001, 0.5)[0], -500)

    def test_known_at_exit(self):
        stats, r, f = self.account()
        self.assertEqual(r[0]["entry"], A + 1300)
        self.assertEqual(r[0]["trigger"], A + 1700)
        self.assertEqual(r[0]["received"], A + 1880)
        self.assertEqual(r[0]["exit"], A + 1980)
        self.assertEqual(r[0]["reason"], "target")
        self.assertAlmostEqual(stats["funding"], -0.5)
        self.assertAlmostEqual(stats["net"], -0.9 - 0.25 - 0.5)

    def test_delayed(self):
        stats, r, f = self.account("wait2")
        self.assertEqual(r[0]["entry"], A + 2100)
        self.assertEqual(r[0]["exit"], A + 2320)
        self.assertAlmostEqual(stats["funding"], 0.0)
        stats, r, f = self.account("wait120")
        self.assertEqual(stats["no_book"], 1)
        self.assertEqual(len(f), 0)

    def test_no_sale_is_not_flat(self):
        self.h = top(np.array([A + 1250]))
        stats, r, f = self.account()
        self.assertEqual(stats["status"], "unclosed")
        self.assertEqual(stats["residual"], 250)
        self.assertTrue(np.isnan(stats["final"]))

    def test_crossed_at_entry_and_partial(self):
        self.o["target"] = 1000.0
        self.o["close"] = 400.0
        stats, r, f = self.account()
        self.assertEqual(r[0]["reason"], "beyond")
        self.assertEqual(r[0]["exit"], A + 1500)
        self.assertEqual(stats["partial"], 1)

    def test_short(self):
        self.o.update(side=-1, target=990.0, stop=1010.0)
        stats, r, f = self.account("plus_one")
        self.assertEqual(r[0]["reason"], "stop")
        self.assertAlmostEqual(stats["funding"], 0.5)
        self.assertAlmostEqual(stats["execution"], 0.05)

    def test_same_minute_different_direction(self):
        d = signal_difference([self.o], [dict(self.o, side=-1)])
        self.assertEqual(d["same_signal"], 0)
        self.assertEqual(d["lost"], 1)
        self.assertEqual(d["extra"], 1)

    def test_no_late_print(self):
        clock = pd.DataFrame({"recv": [A], "offset": [0.0], "uncertainty": [0.0]})
        bar = pd.DataFrame(
            [
                dict(
                    recv=A + M + 620,
                    E=A + M + 550,
                    open_ms=A,
                    o=1,
                    h=2,
                    l=1,
                    c=2,
                    v=2,
                    q=3,
                    n=2,
                    V=2,
                    Q=3,
                )
            ]
        )
        trade = pd.DataFrame(
            [
                dict(T=A + M - 20, p=1, q=1, m=0, f=1, l=1, known=A + M + 275),
                dict(T=A + M - 10, p=2, q=1, m=0, f=2, l=2, known=A + M + 510),
            ]
        )
        z = streams(bar, trade, clock, A + 15 * M)
        self.assertEqual(z["native"].x[0, 3], 2.0)
        self.assertEqual(z["early"].x[0, 3], 1.0)
        self.assertEqual(z["early"].via[0], 2)
        self.assertEqual(z["native"].key[0], A + M + 620)
        self.assertTrue(np.isnan(z["early"].x[1:, 3]).all())

    def test_first_range(self):
        x = np.tile(np.array([1, 1.1, 0.9, 1, 1, 1, 1, 0.5, 0.5]), (1260, 1))
        z = (NY - A) // M
        x[z + 29, 1:4] = [1.2, 0.9, 1.2]
        book = decisions(x, 0.01)["NY_ORB"]
        np.testing.assert_array_equal(book.tickets[:, 0], [z + 30])
        self.assertAlmostEqual(book.tickets[0, 2], 0.9)
        self.assertEqual(book.tickets[0, 5], 1.5)

    def test_frozen_recipe_agreement(self):
        # Left padding with absent bars changes only the time origin.
        rng = np.random.default_rng(42)
        c = np.cumsum(rng.normal(0, 0.1, 1260)) + 100.0
        o = np.r_[100.0, c[:-1]]
        v = rng.uniform(1, 6, len(c))
        a = np.column_stack(
            [
                o,
                np.maximum(o, c) + 0.1,
                np.minimum(o, c) - 0.1,
                c,
                v,
                v * c,
                v,
                0.4 * v,
                0.4 * v * c,
            ]
        )
        original = np.vstack([np.full((W, 9), np.nan), a])
        ref = {"SCALP": scalp(collapse(original, 1))}
        extremes(ref, original, 0.01)
        new = decisions(a, 0.01)
        for k in ("SCALP", "RECLAIM", "SPIKE"):
            np.testing.assert_allclose(new[k].tickets, ref[k].tickets)
            np.testing.assert_array_equal(new[k].long_close, ref[k].long_close)
