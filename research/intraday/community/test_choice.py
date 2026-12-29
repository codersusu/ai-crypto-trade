from datetime import date
import unittest
from unittest.mock import patch
import pandas as pd
import numpy as np
from pandas.testing import assert_frame_equal
import choice_replay as ch
from choice_account import replay
from execution import CASES, DAY, replay as frozen
from recipes import Signals


class Decision(unittest.TestCase):
    def setUp(self):
        self.s = pd.DataFrame(
            [
                dict(
                    month="2025-01",
                    rule=rule,
                    symbol=sym,
                    published=ch.DATES[rule],
                    train_start="2024-07-04",
                    train_stop="2024-12-31",
                    final=balance,
                    trades=n,
                )
                for rule, sym, balance, n in [
                    ("VALUE", "ETHUSDT", 1100, 10),
                    ("VALUE", "BTCUSDT", 1100, 10),
                    ("RECLAIM", "BTCUSDT", 1100, 11),
                    ("SQUEEZE", "ETHUSDT", 2000, 9),
                ]
            ]
        )

    def test_embargo_and_ties(self):
        first = ch.choose(self.s).iloc[0]
        self.assertEqual(
            (first.symbol, first.rule, first.eligible), ("BTCUSDT", "RECLAIM", 3)
        )
        self.assertEqual(ch.dates("2026-12"), (date(2026, 6, 3), date(2026, 11, 30)))
        self.assertEqual(ch.choose(self.s[::-1]).iloc[0].rule, "RECLAIM")

    def test_losers_or_too_few(self):
        self.assertEqual(ch.choose(self.s.assign(final=1000)).iloc[0].symbol, "CASH")
        self.assertEqual(ch.choose(self.s.assign(trades=9)).iloc[0].eligible, 0)

    def test_future(self):
        for f in [
            self.s.assign(next_final=0),
            self.s.assign(train_stop="2025-01-01"),
            self.s.assign(rule="NY_ORB", published=ch.DATES["NY_ORB"]),
        ]:
            with self.assertRaises(AssertionError):
                ch.choose(f)


class Carry(unittest.TestCase):
    def setUp(self):
        self.y = np.tile(
            np.array([1000, 1e6, 5, -1, 0, 0, 1010, 990, 1000, 0], dtype="f8"),
            (2880, 1),
        )
        self.tick = np.tile(
            np.array([10_000_000] * 4 + [100_000], dtype="i4"), (2 * DAY, 1)
        )
        self.zero = np.zeros(0, dtype="i4")
        self.book = Signals(np.array([[120.0, 1, 0, 0, 0, 0, 0]]), self.zero, self.zero)

    def test_exact_frozen(self):
        self.y[360, 3:6] = [21602, 0.001, 1000]
        self.tick[21602, 4] = 10000
        self.tick[21603:21607, :] = 0
        for key in ch.SCENARIOS:
            case = CASES[key]
            base = frozen(self.book, self.tick, self.y, case, 0, 2, channels=True)
            out = replay(self.book, self.tick, self.y, case, 1000)
            for a, b in zip(base, out[:3], strict=True):
                assert_frame_equal(a, b, check_exact=True)

    def test_carry(self):
        self.y[360, 3:6] = [21602, 0.001, 1000]
        d, r, f, c = replay(self.book, self.tick, self.y, CASES["standard"], 873.7)
        self.assertEqual(r.want.iat[0], 218)
        self.assertAlmostEqual(r.paid.iat[0], 0.218)
        self.assertAlmostEqual(d.nav.iat[-1], 873.7 - 0.218 - 218 * 0.0012)
        self.assertLess(max(c.values()), 1e-8)
        self.assertGreater(d.stress.max(), 0)
        self.assertLess(d.stress.max(), 0.01)

    def test_empty(self):
        d, r, f, c = replay(
            self.book.prefix(100), self.tick, self.y, CASES["standard"], 990.0
        )
        self.assertEqual(len(f), 0)
        self.assertEqual(d.nav.iat[-1], 990)

    def test_window(self):
        self.y[360, 3:6] = [21602, 0.001, 1000]
        self.assertEqual(ch.trim_minutes(self.y, 300)[60, 3], 3602)
        b = ch.clip(self.book, 119, 121)
        self.assertEqual(b.tickets[0, 0], 1)
        self.assertEqual(len(ch.clip(self.book, 0, 120).tickets), 0)

    def test_cash_then_trade(self):
        picks = pd.DataFrame(
            [
                dict(month="2025-01", symbol="CASH", rule="CASH"),
                dict(month="2025-02", symbol="BTCUSDT", rule="VALUE"),
            ]
        )
        with patch.object(
            ch, "month_path", return_value=(self.tick, self.y, {"VALUE": self.book})
        ):
            p, w = ch.simulate(
                picks,
                {"BTCUSDT": None},
                date(2025, 2, 3),
                {k: 900 for k in ch.SCENARIOS},
                "check",
            )
        self.assertAlmostEqual(w["standard"], 900 - 225 * 0.0012)
        self.assertTrue(p["performance"].days.eq(33).all())
        self.assertTrue(p["performance"].active.eq(1).all())
