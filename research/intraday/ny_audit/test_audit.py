"""Boundary regressions on synthetic inputs. No network or original caches."""

import unittest
from dataclasses import replace
from types import SimpleNamespace
import numpy as np
import pandas as pd
from common import ms
from features import prev40
from legacy_seconds import exit_order, Spec
from opportunities import direction
from api_audit import independent
from offline import stamp
from sim import (
    BASE,
    CASES,
    Plan,
    Market,
    trade,
    run,
    schedule,
    confirmation,
    floor_usd,
    when,
)
from tape_price import curve, spend
from ridge import fit, walk
from vision import unpack_minute


class Fake(Market):
    def __init__(self):
        a = {k: np.full(2000, 100.0) for k in ("o", "h", "l", "c")}
        a.update(
            v=np.full(2000, 2000.0),
            q=np.full(2000, 200000.0),
            Q=np.full(2000, 120000.0),
        )
        self.bars = {"ETH": a}
        self.spot = {"ETH": {k: x.copy() for k, x in a.items()}}
        self.mark = {}
        self.fund = {}
        self.settle([])

    def settle(self, when_ms, rate=0.001):
        x = np.array(when_ms, dtype=np.int64)
        self.fund["ETH"] = dict(
            ms=x,
            rate=np.full(len(x), rate),
            price=np.full(len(x), 100.0),
            proxy=np.zeros(len(x), dtype=bool),
        )


class Signal(unittest.TestCase):
    def test_calendar(self):
        for day, h in [
            ("2024-03-08", 15),
            ("2024-03-11", 14),
            ("2025-10-31", 14),
            ("2025-11-03", 15),
            ("2026-07-03", 14),
        ]:
            self.assertEqual(independent(day), stamp(day, 10))
            self.assertEqual(stamp(day, 10), ms(day) + h * 3600000)

    def test_boundary_and_tie(self):
        b = np.array([0.006, -0.006, 0.005999, 0.02])
        e = np.array([-0.006, 0.008, 0.001, -0.017])
        k, r, ok = direction(
            b, e, np.ones(4, bool), np.array([True, True, True, False])
        )
        self.assertEqual(k.tolist(), ["BTC", "ETH", "BTC", "BTC"])
        self.assertEqual(ok.tolist(), [True, True, False, False])
        self.assertAlmostEqual(r[0], 0.006)
        self.assertTrue(
            direction(b, e, np.ones(4, bool), np.zeros(4, bool), require_both=False)[2][
                -1
            ]
        )

    @staticmethod
    def line(day, scale=1, price=100):
        start = ms(day) * scale
        return f"{start},{price},104,96,98,1,{start + 60000 * scale - 1},99,2,.4,39.6,0\n".encode()

    def test_microseconds(self):
        for k, d, s in [
            ("spot", "2024-12-31", 1),
            ("spot", "2025-01-01", 1000),
            ("m1", "2025-01-01", 1),
        ]:
            x, a = unpack_minute(self.line(d, s), k, d)
            self.assertEqual(a["missing"], 1439)
            self.assertEqual(x[0, 3], 98.0)
            with self.assertRaises(ValueError):
                unpack_minute(self.line(d, 1000 // s), k, d)

    def test_duplicate_conflict(self):
        day = "2023-01-01"
        value = self.line(day)
        a, b = unpack_minute(value + value, "m1", day)
        self.assertEqual(b["duplicates"], 1)
        self.assertTrue(np.isfinite(a[0]).all())
        x, y = unpack_minute(
            value
            + self.line(day, price=101)
            + self.line(day).replace(
                str(ms(day)).encode(), str(ms(day) + 60000).encode()
            ),
            "m1",
            day,
        )
        self.assertEqual(y["conflict"], 2)
        self.assertTrue(np.isnan(x[0]).all())

    def test_hold_time_and_clock(self):
        p = SimpleNamespace(t=2, date="2024-03-08", asset="ETH", price=100.0, side=-1)
        q = schedule(p, "dual", False)
        self.assertEqual((q.judgment, q.duration), (243, 241))
        self.assertEqual(trade(Fake(), q)["end"], 244)
        self.assertEqual(trade(Fake(), schedule(p, "dual", True))["end"], 483)

    def test_no_incomplete_flow(self):
        m = Fake()
        r = SimpleNamespace(asset="ETH", t=2, side=1)
        a, b, choice = confirmation(m, r)
        self.assertTrue(choice)
        m.spot["ETH"]["Q"][243] = 0
        self.assertEqual(confirmation(m, r), (a, b, choice))
        m.bars["ETH"]["q"][3] = 0
        self.assertFalse(confirmation(m, r)[2])
        m.bars["ETH"]["q"][3] = 200000.0
        m.spot["ETH"]["Q"][:] = 100000.0
        self.assertFalse(confirmation(m, r)[2])
        for book in (m.spot, m.bars):
            book["ETH"]["Q"][:] = 40000
        r.side = -1
        self.assertTrue(confirmation(m, r)[2])


class Ledger(unittest.TestCase):
    def setUp(self):
        self.m = Fake()
        self.plan = Plan("2023-01-03", "ETH", 1, 2, 4, 100.0)

    def test_fee_and_turnover(self):
        for c, fee in [(BASE, 0.96), (CASES["joint"], 1.92)]:
            t = trade(self.m, self.plan, c)
            self.assertEqual(t["qty"], 6)
            self.assertAlmostEqual(t["net"], -fee)
            self.assertAlmostEqual(t["turnover"], 1200.0)
        x, _ = run(self.m, [self.plan, replace(self.plan, t=12)])
        self.assertAlmostEqual(x.iloc[1].before, 999.04)
        self.assertEqual(x.iloc[1].lots, 5994)
        with self.assertRaises(AssertionError):
            run(self.m, [self.plan, self.plan])

    def test_funding_boundary(self):
        self.m.settle([when(3), when(3) + 1, when(7), when(7) + 1])
        for u in (-1, 1):
            t = trade(self.m, replace(self.plan, side=u))
            self.assertEqual(t["settlement_count"], 2)
            self.assertAlmostEqual(t["funding"], -1.2 * u)

    def test_partial_and_retry(self):
        self.m.bars["ETH"]["v"][7:10] = [200.0, 0.0, 400.0]
        self.m.settle([when(7), when(8)])
        trail = []
        t = trade(self.m, self.plan, events=trail, risk=True)
        self.assertEqual((t["parts"], t["end"], t["wait_out"]), (2, 9, 2))
        self.assertAlmostEqual(t["funding"], -1.0)
        self.assertEqual(sum(r["qty"] for r in trail if r["action"] == "close"), 6)
        self.assertAlmostEqual(sum(r["flow"] for r in trail), t["net"])
        self.assertEqual(
            next(
                r["qty"]
                for r in trail
                if r["action"] == "funding" and r["time_ms"] == when(8)
            ),
            4,
        )

    def test_lot_and_volume(self):
        a = self.m.bars["ETH"]
        a["v"][3] = 345.62
        self.assertEqual(trade(self.m, self.plan)["lots"], 3456)
        a["v"][3] = 0.0
        self.assertEqual(trade(self.m, self.plan)["status"], "no_capacity")
        q = trade(self.m, self.plan, replace(BASE, enter_wait=1))
        self.assertEqual(q["entry"], 4)
        self.assertEqual(q["end"], 7)
        self.assertEqual(trade(self.m, self.plan, balance=3)["status"], "minimum")
        self.assertEqual(
            [
                floor_usd("BTC", d)
                for d in ["2023-11-01", "2023-11-02", "2026-04-14", "2026-04-15"]
            ],
            [5, 100, 100, 50],
        )

    def test_tape_inclusive_exclusive(self):
        t = np.array([499, 500, 500, 600, 60499, 60500])
        size = np.array([10.0, 1.0, -9.0, 2.0, 0.5, 50])
        p = np.array([1.0, 10.0, 100.0, 20.0, 50.0, 50.0])
        c = curve(t, p, size, 1, 0, 500)
        n, px, total, ts = spend(c, 2, 0.01, 0.01, 60499)
        self.assertEqual((n, total, ts), (2, 3.5, 600))
        self.assertAlmostEqual(px, 15.0)
        n, px, total, ts = spend(c, 5, 0.01, 0.01, 60499)
        self.assertEqual(n, 3)
        self.assertAlmostEqual(px, 50 / 3)

    def test_barrier_precedence(self):
        a = np.full((15000, 5), 1000000, dtype="i8")
        p = SimpleNamespace(side=1, stop=99.0)
        a[0, 1] = 1040000
        self.assertEqual(exit_order(a, 0, p, 100.0, Spec())[:2], (14400, 1))
        a[1, 2] = 980000
        a[1, 1] = 1030000
        self.assertEqual(exit_order(a, 0, p, 100.0, Spec())[:2], (4, 3))
        self.assertEqual(exit_order(a, 0, p, 98.0, Spec())[:2], (3, 7))


class Model(unittest.TestCase):
    def test_last_40_is_lagged(self):
        x = pd.Series(np.arange(45, dtype=float))
        x.iloc[40] = np.nan
        a = prev40(x)
        self.assertTrue(pd.isna(a.iloc[39]))
        self.assertAlmostEqual(a.iloc[40], 19.5)
        self.assertAlmostEqual(a.iloc[41], 19.5)
        self.assertAlmostEqual(a.iloc[42], 20.525)

    def test_missing_and_intercept(self):
        a = np.array([[1.0, np.nan], [3.0, np.nan], [np.nan, np.nan]])
        f = fit("M2", a, [1, 2, 3])
        self.assertAlmostEqual(f.sd[0], 1.0)
        self.assertAlmostEqual(f.coef[1], 0.0)
        self.assertAlmostEqual(f.intercept, 2.0)
        g = fit("F", a, [910, 500, 500])
        self.assertAlmostEqual(g.predict(a)[0], 500)
        self.assertEqual(g.penalty, 3)
        self.assertTrue((abs(g.transform([[9000, np.nan]])) <= 4).all())

    def test_month_cutoff_and_future_perturbation(self):
        dates = pd.date_range("2022-08-01", "2023-02-28").strftime("%Y-%m-%d")
        x = pd.DataFrame(dict(date=dates, col=np.arange(len(dates))))
        y = pd.DataFrame(
            dict(
                date=dates,
                net_bp_4=np.arange(len(dates), dtype=float),
                exit_ms_4=[stamp(d, 14) for d in dates],
            )
        )
        t = stamp("2023-01-01", 0)
        y.loc[y.date == "2022-12-31", "exit_ms_4"] = t

        def predict():
            return walk(
                x,
                y,
                "M2",
                first="2023-01",
                last="2023-02",
                features=["col"],
                detail=True,
            )

        a, log, _ = predict()
        self.assertEqual(log.iloc[0]["last"], "2022-12-30")
        y.loc[y.date >= "2022-12-31", "net_bp_4"] = -999
        b, _, _ = predict()
        np.testing.assert_equal(a[dates < "2023-02-01"], b[dates < "2023-02-01"])
        self.assertFalse(
            np.array_equal(a[dates >= "2023-02-01"], b[dates >= "2023-02-01"])
        )


class ScoreIntervals(unittest.TestCase):
    def test_rounding_enclosure(self):
        from score_bounds import step_interval

        rng = np.random.default_rng(9987)
        for _ in range(500):
            a, cost, g = rng.uniform(0.01, 100, 3)
            b = a + g
            delta = rng.uniform(-0.90, 1.1) * cost
            left, right = step_interval(a, b, cost, delta)
            grid = np.linspace(a, b, 500)
            cases = grid + np.floor(grid / cost + 1e-10) * delta
            self.assertLessEqual(left, cases.min())
            self.assertGreaterEqual(right, cases.max())

    def test_exhaustive_enclosure(self):
        from itertools import combinations
        from math import floor
        from score_bounds import reachable

        rows = [
            SimpleNamespace(
                reference=price,
                step=1.0,
                net=delta,
                lots=1,
                minimum=5,
                parts=1,
                wait_out=0,
                entry_px=price,
                volume=100000,
                exit_volume=100000,
                M2_bp=score,
            )
            for price, delta, score in [
                (8, 2, 7),
                (15, 1, -1),
                (7, -2, 2),
                (4, 1, -2),
                (25, -4, 4),
                (30, 1, -7),
            ]
        ]
        accounts = []
        for pair in combinations(range(1, 5), 2):
            bal = 1000.0
            for j in (0, *pair):
                r = rows[j]
                bal += floor(0.6 * bal / r.reference + 1e-10) * r.net
            accounts.append(bal)
        x = reachable((1000.0, 1000.0), rows, 3, 5.0)
        self.assertLessEqual(x[0], min(accounts))
        self.assertGreaterEqual(x[1], max(accounts))
        self.assertIsNone(reachable((1000.0, 1000.0), rows, 6, 5.0))


class Exchange(unittest.TestCase):
    def test_receipt_clocks(self):
        from coinbase_arrival import measure

        end = 2_000_000_000
        # The arriving event exactly on the upper exchange-time boundary
        # belongs to the next candle, even with zero vendor latency.
        a = pd.DataFrame(
            {
                "timestamp": [
                    end - 1_800_000_001,
                    end - 1_800_000_000,
                    end - 300,
                    end - 1,
                    end,
                ],
                "local_timestamp": [
                    end - 1_800_000_001,
                    end - 1,
                    end,
                    end + 500_000,
                    end,
                ],
                "amount": [9.0, 1.0, 2.0, 4.0, 8.0],
                "id": [2, 3, 4, 6, 7],
            }
        )
        got = measure(a, end)
        self.assertEqual(got["n"], 3)
        self.assertEqual(got["volume"], 7)
        self.assertEqual(got["absent"], 1)
        self.assertEqual(got["volume_0"], 3)
        self.assertEqual(got["volume_500"], 7)
        self.assertEqual(got["missing_0"], 1)

    def test_roundtrip(self):
        import csv
        import io
        from ledger_compare import account, compare, DAILY, FLOW

        for flows, fields in [(True, FLOW), (False, DAILY)]:
            data = list(account(flows=flows))
            buf = io.StringIO()
            writer = csv.DictWriter(buf, fieldnames=fields)
            writer.writeheader()
            writer.writerows(data)
            buf.seek(0)
            diff, info = compare(data, csv.DictReader(buf), fields)
            self.assertFalse(diff)
            self.assertEqual(info["unreported_nonempty_cells"], 0)
            self.assertGreater(info["compared_cells"], 2000)
            if not flows:
                self.assertEqual(len(data), 385)
                self.assertEqual(sum(r["selected"] == "1" for r in data), 168)

    def test_detect_mismatch(self):
        import io
        import csv
        from ledger_compare import compare, DAILY

        clean = dict.fromkeys(DAILY, "")
        clean.update(
            date="2023-01-03",
            asset="ETH",
            side="-1",
            selected="1",
            gross="4.3",
            funding="-0.22",
            net="2.71",
            commission="0.50",
            entry_ms="1672758060000",
        )
        other = io.StringIO(
            "date,asset,side,funding,commission,entry_ms\n"
            "2023-01-03,ETH,-1,0.22,5,1672758060001\n"
            "2023-01-04,ETH,-1,,,\n"
        )
        d, summary = compare([clean], csv.DictReader(other), DAILY)
        self.assertEqual(
            {v[2] for v in d}, {"row", "funding", "commission", "entry_ms"}
        )
        self.assertEqual(summary["unreported_nonempty_cells"], 3)
        for bad in [
            "date,side\n2023-01-03,-1\n2023-01-03,1\n",
            "date,side\n2023-01-03,nan\n",
            "date,side,side\n2023-01-03,1,-1\n",
            "date,select\n2023-01-03,1\n",
        ]:
            with self.assertRaises(ValueError):
                compare([clean], csv.DictReader(io.StringIO(bad)), DAILY)

    def test_disclosed_okx_subset(self):
        import csv
        from decimal import Decimal
        from ledger_compare import account, compare, DAILY
        from common import SRC

        for method in ["dual", "F"]:
            data = list(account("okx", "dec", "M2_" + method, trades_only=True))
            with (SRC / f"listed_okx_{method}.csv").open() as f:
                diff, info = compare(data, csv.DictReader(f), DAILY, Decimal("0.005"))
            self.assertEqual(info["shared_keys"], 4)
            self.assertEqual(info["compared_cells"], 10)
            fields = [(d[0], d[2]) for d in diff]
            expected = [("2026-12-10", "row")]
            if method == "F":
                expected.insert(0, ("2026-12-04", "net"))
            self.assertEqual(fields, expected)


if __name__ == "__main__":
    unittest.main()
