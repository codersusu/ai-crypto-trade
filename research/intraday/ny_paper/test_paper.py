"""Offline acceptance tests. No network, credentials or calendar dependence."""

import copy
from datetime import date
import unittest
from tempfile import TemporaryDirectory
from concurrent.futures import ThreadPoolExecutor

from foundation import F, M, Store, START, Invalid, decision, stamp, target, weekdays
from execution import (
    MODELS,
    book,
    controls,
    paired,
    fill,
    grid,
    requested,
    absent,
    volume,
)
from ledger import account, initial, mark, risk_record, funding_event
from public_feed import Public, eligible
from signals import seed, select, route
from streams import confirms
from monitor import posted, pending, announce, assess
from paper import identity, prior_capital, next_session
from window import capture_one
from comparator import reconcile

T = 1_800_000
K = "FOOUSDT"
INFO = dict(
    symbol=K,
    step=0.1,
    tick=0.1,
    minimum=0.1,
    maximum=100,
    floor=5,
    up=1.1,
    down=0.90,
    max_price=1000,
    min_price=1,
)
TICKET = dict(symbol=K, side=1, info=INFO, close=100)


def fake_frame():
    def q(t, u):
        return dict(
            conn=1,
            rx=t,
            E=t - 50,
            T=t - 55,
            u=u,
            pu=u - 1,
            a=[[100.1, 1.1], [100.2, 2.4]],
            b=[[99.9, 1.7], [99.8, 2.9]],
        )

    return dict(
        symbol=K,
        planned=T + 500,
        sent=T + 500,
        arrive=T + 750,
        checked=T + 750,
        clock=dict(offset=0, uncertainty=100),
        depth=[q(T + 380, 101), q(T + 620, 102)],
        mark=dict(E=T, rx=T + 55, p=100, T=3600000),
        errors=[],
    )


def fake_obs():
    def bar(t, v, b):
        return [t, 100, 101, 99, 100, v, t + M - 1, v * 100, 5, b, b * 101]

    return dict(
        start=T,
        finalized=T + M,
        bars=[bar(T - M, 4500, 1000), bar(T, 3000, 350)],
        trades=[
            [T + 499, 10, 99.0, 50.0, 1],
            [T + 500, 11, 101.0, 120.0, 1],
            [T + 501, 12, 100.0, 20.0, -1],
            [T + 502, 13, 102.0, 180.0, 1],
        ],
    )


def leg(t, opening, lots, px, intent=None, side=1):
    intent = lots if intent is None else intent
    x = fill(
        "BOOK", INFO, intent, intent, lots, px, side if opening else -side, arrival=t
    )
    return dict(t=t, opening=opening, orders={"BOOK": x})


class SignalTest(unittest.TestCase):
    def setUp(self):
        self.rows = [
            dict(symbol=k, change=0.0)
            for k in ["BTCUSDT", "ETHUSDT", K] + [f"A{i}USDT" for i in range(33)]
        ]
        self.rows[2]["change"] = -0.025
        self.hist = [(d, {K: 0.008}) for d in weekdays(START, 20)]

    def test_seed_dates(self):
        self.assertEqual(len(seed()["obs"]), 40)
        self.assertEqual(max(seed()["obs"]), "2026-12-25")
        self.assertEqual(F["id"], "NY8-U_KEEP_range-v1")

    def test_trading_clock(self):
        for d, hour in [
            (date(2026, 3, 6), 15),
            (date(2026, 3, 9), 14),
            (date(2026, 11, 2), 15),
        ]:
            self.assertIn(f"T{hour}:00:00", stamp(decision(d)))
            self.assertEqual(target(d) - decision(d), M)
            self.assertEqual(target(d, True) - target(d), 480 * M)

    def test_major_priority_tie_and_range(self):
        self.rows[0]["change"] = -0.006
        self.rows[1]["change"] = 0.006
        x = select(self.rows, self.hist)
        self.assertEqual(route(x, 2.1)[0]["symbol"], "BTCUSDT")
        self.assertEqual(x["alt"]["symbol"], K)

    def test_fallback_only_and_incomplete_signal(self):
        x = select(self.rows, self.hist)
        self.assertEqual(route(x, 1.999)[0]["symbol"], K)
        self.assertEqual(route(x, 2), (None, "range_filter"))
        self.assertEqual(route(x, None), (None, "missing_range"))
        self.rows[0]["change"] = None
        self.assertEqual(select(self.rows, self.hist)["reason"], "incomplete_major")
        self.rows[0]["change"] = 0.0
        self.rows[-1]["error"] = "late"
        self.assertEqual(select(self.rows, self.hist)["reason"], "incomplete_pool")

    def test_minimum_history_and_identity(self):
        self.assertIsNone(select(self.rows, self.hist[1:])["alt"])
        self.assertIsNone(select(self.rows, [(d, {K: 0}) for d, _ in self.hist])["alt"])
        self.rows[2]["onboard"] = decision(START) - 10 * M
        self.assertIsNone(select(self.rows, self.hist)["alt"])

    def test_eligibility_all_days(self):
        from foundation import midnight, D

        asof = date(2026, 12, 28)
        start = midnight(asof) - 89 * D
        data = [[start + j * D, 1, 6e6, 3e6] for j in range(90)]
        self.assertEqual(
            eligible(data + [[midnight(asof) + D, 1, 0, 0]], start, asof), 6e6
        )
        self.assertIsNone(eligible(data[1:], start, asof))
        self.assertIsNone(eligible(data, start + D, asof))
        data[-1][2:] = [100, 50]
        self.assertIsNone(eligible(data, start, asof))

    def test_kline_closure(self):
        row = fake_obs()["bars"][-1]
        k = dict(zip(("t", "o", "h", "l", "c", "v", "T", "q", "n", "V", "Q"), row))
        k.update(i="1m", x=True)
        self.assertTrue(confirms({"k": k}, row))
        k["v"] -= 10
        self.assertFalse(confirms({"k": k}, row))
        k.update(x=False, v=row[5])
        self.assertFalse(confirms({"k": k}, row))


class ExecutionTest(unittest.TestCase):
    def test_order_size(self):
        self.assertEqual(requested(INFO, 100, 1000), 60)
        self.assertEqual(grid(INFO, 2, 100, True), 0)
        self.assertEqual(grid(INFO, 2, 100, False), 2)
        self.assertEqual(grid(INFO, 1200, 100, False), 1000)

    def test_book_both_sides_and_cost_identity(self):
        for side, qty in ((1, 35), (-1, 46)):
            x = book(INFO, 100, 60, side, True, fake_frame())
            self.assertEqual(x["lots"], qty)
            self.assertEqual(x["status"], "partial")
            self.assertAlmostEqual(
                x["quote_cost_bp"],
                sum(
                    x[y] for y in ("wait_bp", "spread_bp", "impact_bp", "commission_bp")
                ),
            )
            self.assertLess(x["top"]["lots"], qty)
            self.assertEqual(x["extra"], 0)

    def test_off_grid_and_price_band(self):
        f = fake_frame()
        f["mark"]["p"] = 91.0
        x = book(INFO, 100, 60, 1, True, f)
        self.assertEqual(x["lots"], 11)
        self.assertAlmostEqual(x["limit"], 100.1)
        self.assertEqual(book(INFO, 100, 2, 1, True, f)["status"], "minimum")

    def test_zero_liquidity_not_missing(self):
        f = fake_frame()
        f["depth"][-1]["a"] = [[100.3, 1e5]]
        x = book(INFO, 100, 60, 1, True, f)
        self.assertEqual((x["status"], x["lots"]), ("unfilled", 0))
        pair = paired(INFO, 100, x, fake_obs(), True, True)
        self.assertTrue(pair["quantity_valid"])
        self.assertFalse(pair["cost_valid"])
        self.assertFalse(
            paired(
                INFO, 100, absent("BOOK", INFO, 60, 1, "gap"), fake_obs(), True, True
            )["quantity_valid"]
        )

    def test_future_not_seen(self):
        f = fake_frame()
        x = book(INFO, 100, 60, 1, True, f)
        q = copy.deepcopy(f["depth"][-1])
        q.update(u=103, pu=102, rx=T + 751, a=[[100.1, 1000]])
        f["depth"].append(q)
        self.assertEqual(book(INFO, 100, 60, 1, True, f), x)
        q.update(rx=T + 710, E=T + 751)
        self.assertEqual(book(INFO, 100, 60, 1, True, f), x)

    def test_market_data_errors(self):
        for mutate in [
            lambda f: f["depth"][1].update(pu=5),
            lambda f: f["depth"][1].update(conn=2),
            lambda f: f["depth"][0].update(T=T - 600),
            lambda f: f["depth"][1].update(b=[[103, 1]]),
            lambda f: f.update(checked=T + 2000),
            lambda f: f.update(mark=None),
            lambda f: f["clock"].update(uncertainty=501),
            lambda f: f["clock"].update(offset=501),
            lambda f: f.update(errors=[dict(stream="public", ms=T + 600)]),
        ]:
            f = fake_frame()
            mutate(f)
            self.assertEqual(book(INFO, 100, 60, 1, True, f)["status"], "missing", f)

    def test_proxy_caps_and_signed_tape(self):
        z = fake_obs()
        a = controls("MINUTE", INFO, 100, 60, 1, True, z, True)
        self.assertEqual((a["cap"], a["lots"], a["price"]), (45, 30, 100))
        self.assertAlmostEqual(a["paid"], 300 * 0.0008)
        f = controls("FLOW", INFO, 100, 20, 1, False, z, True)
        self.assertEqual((f["cap"], f["lots"], f["last"]), (20, 20, T + 502))
        self.assertAlmostEqual(f["price"], 101.4)
        g = controls("FLOW", INFO, 100, 60, -1, False, z, True)
        self.assertEqual(g["lots"], 2)
        self.assertEqual(g["price"], 100)

    def test_retry_uses_directional_vwap(self):
        z = fake_obs()
        x = controls("FLOW", INFO, 100, 60, 1, False, z, False)
        self.assertEqual(x["lots"], 35)
        self.assertAlmostEqual(x["price"], 101)
        self.assertAlmostEqual(volume(z["bars"][-1], -1)[0], 2650)
        z["finalized"] -= 1
        with self.assertRaises(Invalid):
            controls("MINUTE", INFO, 100, 60, 1, False, z, True)

    def test_equal_quantity_can_differ_in_cost(self):
        x = book(INFO, 100, 60, 1, True, fake_frame())
        p = paired(INFO, 100, x, fake_obs(), True, True)
        self.assertFalse(p["contrast"])
        self.assertEqual(p["rates"]["MINUTE"], p["rates"]["FLOW"])
        self.assertTrue(p["cost_valid"])
        self.assertNotEqual(p["cost_error_bp"]["MINUTE"], p["cost_error_bp"]["FLOW"])
        self.assertAlmostEqual(p["cost_bp"]["BOOK"], x["quote_cost_bp"])

    def test_missing_flow_does_not_invalidate_minute_ledger(self):
        z = dict(fake_obs(), trade_error="tape gap")
        self.assertEqual(
            controls("FLOW", INFO, 100, 60, 1, True, z, True)["status"], "missing"
        )
        self.assertNotEqual(
            controls("MINUTE", INFO, 100, 60, 1, True, z, True)["status"], "missing"
        )
        self.assertFalse(reconcile(z["trades"], z["bars"][1])["matches"])


class LedgerTest(unittest.TestCase):
    def test_partial_and_funding(self):
        for side in (-1, 1):
            legs = [
                leg(T, True, 60, 100, side=side),
                leg(T + 15, False, 10, 110, 60, side),
                leg(T + 30, False, 50, 90, 50, side),
            ]
            funds = [
                dict(time=T + j, rate=0.001, mark=100) for j in (0, 10, 15, 20, 40)
            ]
            a = account("BOOK", 1000, dict(TICKET, side=side), legs, funds)
            self.assertEqual(a["gross"], -40 * side)
            self.assertAlmostEqual(a["funding"], -1.7 * side)
            self.assertEqual(a["left"], 0)
            self.assertAlmostEqual(
                a["cash"], 1000 - 41.7 * side - 0.0005 * (600 + 110 + 450)
            )
            self.assertEqual(a["end"], T + 30)
            self.assertEqual(len(a["moves"]), 6)
            self.assertAlmostEqual(a["commission"], a["turnover"] * 0.0005)

    def test_negative_balance_and_no_resurrection(self):
        s = dict(TICKET, side=-1)
        legs = [leg(T, True, 60, 100, side=-1), leg(T + M, False, 60, 95, side=-1)]
        a = account("BOOK", 1000, s, legs, [])
        self.assertGreater(a["cash"], 1000)
        r = risk_record(a, [(T + 1000, 255), (T + 2000, 300), (T + 3000, 95)])
        self.assertEqual(r["stop"], T + 1000)
        self.assertEqual(r["ruin"], T + 2000)
        self.assertGreater(r["drawdown"], 1)
        self.assertTrue(mark(account("BOOK", 1000, s, legs, [], T + 2000), 255)["halt"])

    def test_official_full_minutes_only(self):
        legs = [
            leg(T + 750, True, 60, 100, side=-1),
            leg(T + 2 * M + 750, False, 60, 99, side=-1),
        ]
        a = account("BOOK", 1000, dict(TICKET, side=-1), legs, [])
        bars = [[T + j * M, 100, 400, 99, 100] for j in range(3)]
        risk = assess(
            a, [(T + 1000, 100), (T + 2 * M, 99)], dict(bars=bars, complete=True)
        )
        self.assertIsNone(risk["ruin"])
        self.assertEqual(risk["official"]["ruin"], T + 2 * M - 2)
        self.assertEqual(risk["gaps"], 1)

    def test_double_entry_duplicate_funding_and_overfill(self):
        a = leg(T, True, 60, 100)
        bad = leg(T + 500, False, 79, 100)
        f = dict(time=T + 125, rate=0.1, mark=100)
        for legs, fs in (([a, a], []), ([a, bad], []), ([a], [f, f])):
            with self.assertRaises(Invalid):
                account("BOOK", 1000, TICKET, legs, fs)

    def test_only_settled_funding(self):
        with TemporaryDirectory() as path:
            s = Store(path)
            announce(s, "test", dict(T=T, E=T - 20, rx=T - 12, r=0.25))
            self.assertEqual(pending(s, "test", T - 30, T - 2), [])
            self.assertEqual(pending(s, "test", T - 30, T + 2), [T])
            self.assertEqual(posted(s, "test"), [])
            x = funding_event(
                dict(fundingTime=T + 1, markPrice="99", fundingRate=".0001")
            )
            s.put("test/funds/f1", dict(event=x))
            self.assertEqual(pending(s, "test", T - 30, T + 2), [])
            self.assertNotEqual(posted(s, "test")[0]["rate"], 0.25)


class OperationsTest(unittest.TestCase):
    def test_immutable_store(self):
        with TemporaryDirectory() as path:
            s = Store(path)
            identity(s)
            with s.lock():
                with self.assertRaises(Invalid):
                    with Store(path).lock():
                        pass
            s.put("test/item", dict(x=1))
            self.assertEqual(s.keys("test"), ["test/item"])
            with self.assertRaises(FileExistsError):
                s.put("test/item", dict(x=2))
            with self.assertRaises(Invalid):
                s.put("test/item", dict(x=2), replace=True)
            with self.assertRaises(Invalid):
                s.put("../escape", dict(x=1))
            original = s.path("test/item").read_bytes()
            s.path("test/item2").write_bytes(original)
            with self.assertRaises(Invalid):
                s.get("test/item2")

    def test_api_denied(self):
        a = Public()
        for route_name in ("account", "order", "../order", "listenKey", "balance"):
            with self.assertRaises(Invalid):
                a.get(route_name)

    def test_resume_from_evidence_before_posting(self):
        with TemporaryDirectory() as path, ThreadPoolExecutor(1) as pool:
            s = Store(path)
            s.put(f"dry/frame/{T}", fake_frame())
            args = (None, s, "dry", T, TICKET, 60, True, True, pool)
            one, _ = capture_one(*args)
            two, _ = capture_one(*args)
            self.assertEqual(one, two)
            self.assertEqual(len(s.keys("dry/book")), 1)
            with self.assertRaises(Invalid):
                capture_one(None, s, "dry", T, TICKET, 59, True, True, pool)

    def test_no_late_backfill(self):
        with TemporaryDirectory() as path, ThreadPoolExecutor(1) as pool:
            s = Store(path)
            x, _ = capture_one(None, s, "dry", T, TICKET, 60, True, True, pool)
            self.assertEqual(x["status"], "missing")
            self.assertEqual(x["problem"], "missed sample")

    def test_restart_and_risk_gate(self):
        with TemporaryDirectory() as path:
            s = Store(path)
            self.assertEqual(next_session(s, decision(START)), START)
            self.assertEqual(prior_capital(s, START), initial())
            s.put("start/2026-12-30", dict(capital=initial()))
            self.assertEqual(next_session(s, decision(date(2027, 1, 1))), START)
            s.put("result/2026-12-30", dict(blocked=["FLOW"], closing=initial()))
            self.assertEqual(next_session(s, decision(START)), date(2026, 12, 31))
            with self.assertRaises(Invalid):
                prior_capital(s, date(2026, 12, 31))
            self.assertEqual(set(initial()), set(MODELS))


if __name__ == "__main__":
    unittest.main()
