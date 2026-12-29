"""Small independent examples; no raw archives, download or account needed."""

import unittest
import numpy as np
from panel import N, Q, V, B, C, ACTIVE, minute_to_five
from positioning import parse
from signals import cross, oi_classes, ratios, settlement
from news import matches
from replay import Account, Scenario, compile_ledger
from verify import check_fill_cash, check_inventory


def tiny(days=2, extra=0):
    # One warm-up day plus a small calendar. Extra assets can replace leavers.
    a = Account.__new__(Account)
    a.lib = compile_ledger()
    n = (N + extra) * (days + 1)
    a.info = np.array(
        [(d, k) for k in range(N + extra) for d in range(-1, days)], dtype="i4"
    )
    a.ranks = np.array(
        [[(days + 1) * k + d + 1 for k in range(N)] for d in range(days)], dtype="i4"
    )
    a.rules = np.tile([0.1, 25.0, 1e6], (n, 1))
    a.static = a.rules.copy()
    a.tape = np.full((n, 1440, 4), 10.0)
    a.tape[:, :, 3] = 1e6
    a.mark = np.full((n, 288, 4), 10.0)
    a.five = np.full((n, 288, 8), 10.0)
    a.fund = np.full((n, 24, 2), np.nan)
    a.direct = None
    s = np.zeros((96 * days, N), dtype="i1")
    return a, s


class LedgerTests(unittest.TestCase):
    def test_roundtrip(self):
        a, s = tiny()
        s[0, 0] = 1
        a.tape[1, 2, :2] = [10.0, 10.1]
        a.tape[1, 62, :2] = [11.0, 11.1]
        a.fund[1, 0] = [0.99, 0]
        a.fund[1, 1] = [0.001, 4]
        d, z = a.run(s, 60, stop=2, log=True)
        self.assertEqual(list(z.minute), [2, 60, 62])
        self.assertEqual(list(z.action), [1, 3, 2])
        self.assertAlmostEqual(
            d.nav.iloc[-1], 1000 + 5 * 0.9 - 0.0012 * 5 * 21.1 - 0.05
        )
        self.assertAlmostEqual(d.shortfall.sum(), 0.5)
        self.assertAlmostEqual(d.payments.sum(), 0.05)
        self.assertEqual(d.receipts.sum(), 0)
        self.assertAlmostEqual(d.price.sum(), 4.5)
        self.assertTrue((d.open_end == 0).all())

    def test_partial(self):
        a, s = tiny()
        s[0, 0] = -1
        a.tape[1, 2, 3] = 2100
        a.tape[1, 17, 3] = 1300
        a.tape[1, 18, 3] = 10000
        a.tape[1, 17, :2] = [9, 9.5]
        d, z = a.run(s, 15, stop=2, log=True)
        np.testing.assert_allclose(z.signed_qty, [-2.1, 1.3, 0.8])
        self.assertEqual(list(z.minute), [2, 17, 18])
        self.assertEqual(d.partial_entry.sum(), 1)
        self.assertEqual(d.partial_exit.sum(), 1)
        self.assertEqual(d.exit_retry.sum(), 1)
        self.assertAlmostEqual(d.price.sum(), 0.65)

    def test_exit_failure(self):
        a, s = tiny()
        s[0, 0] = 1
        a.tape[1, 17:, 3] = 0
        d, z = a.run(s, 15, stop=1, log=True)
        self.assertEqual(list(z.action), [1, 4])
        self.assertEqual(d.forced.sum(), 1)
        self.assertAlmostEqual(d.nav.iloc[0], 1000 - 2.5 - 0.06)
        e, _ = a.run(s, 15, stop=1, case=Scenario(severe=True))
        self.assertAlmostEqual(e.nav.iloc[0], 1000 - 50 - 0.06)

    def test_crossday_identity(self):
        a, s = tiny()
        s[95, 0] = -1
        a.ranks[1] = np.roll(a.ranks[1], 1)
        a.fund[2, 0] = [0.01, 5]
        a.tape[2, 47, :2] = [9.5, 9.0]
        d, z = a.run(s, 60, stop=2, log=True)
        self.assertEqual(list(z.row), [1, 2, 2])
        self.assertEqual(list(z.minute), [1427, 1440, 1487])
        self.assertAlmostEqual(d.receipts.sum(), 0.5)
        self.assertAlmostEqual(d.nav.iloc[-1], 1000 + 2.5 + 0.5 - 0.0012 * 97.5)
        self.assertEqual(list(d.open_end), [1, 0])
        x, _ = a.run(s, 60, stop=2, case=Scenario(funding=2))
        self.assertAlmostEqual(d.nav.iloc[-1] - x.nav.iloc[-1], 0.5)

    def test_outage_without_reranking_and_with_funding(self):
        import pandas as pd
        from unittest.mock import patch
        from panel import CAL
        from accounting import reconstruct
        from evaluate import recovery

        a, s = tiny(days=3, extra=1)
        # A long entered before midnight drops out of both subsequent rankings.
        a.ranks[1:, 0] = [4 * N + 2, 4 * N + 3]
        a.z = pd.DataFrame({"symbol": ["a" + str(x) for x in a.info[:, 1]], "rank": -1})
        a.z.loc[a.ranks.ravel(), "rank"] = np.tile(np.arange(1, N + 1), 3)
        s[95, 0] = 1
        s[96, 1] = 1
        a.fund[2, [0, 8, 16], 0] = 0.001
        a.fund[3, 0] = [0.002, 4]
        # The first minute back caps the first two fills at 2 units each.
        a.tape[3, 0, 3] = 2000
        a.tape[3, 0, :2] = [9, 9.5]
        a.tape[3, 1, :2] = [9.5, 10]
        case = Scenario(outage=True)
        with (
            patch("replay.CAL", CAL[:3]),
            patch("replay.OUTAGES", ["2021-01-02"]),
            patch("evaluate.OUTAGES", ["2021-01-02"]),
        ):
            d, z = a.run(s, 60, stop=3, case=case, log=True)
            self.assertEqual(
                list(z.minute), [1427, 1440, 1920, 2400, 2880, 2880, 2881, 2882]
            )
            self.assertEqual(list(z.signed_qty), [5, 0, 0, 0, 0, -2, -2, -1])
            self.assertAlmostEqual(d.nav.iloc[-1], 1000 - 3 - 0.25 - 0.0012 * 97)
            self.assertEqual(d.forced.sum(), 0)
            ep, stats = reconstruct(a, s, 60, 0, 3, case, d, z)
            self.assertEqual(stats["same_minute"], 1)
            self.assertEqual(stats["positive_ms"], 1)
            self.assertAlmostEqual(stats["abs_overlap_usdt"], 0.04)
            (rec,) = recovery(a, "TEST", "whole", 60, ep, z)
            self.assertFalse(rec["ranked_on_exit"])
            self.assertEqual(rec["exit_fills"], 3)
            self.assertEqual(rec["first_close_qty"], 2)
            self.assertEqual(rec["first_volume"], 2000)
            self.assertAlmostEqual(rec["last_px"], 10)
            self.assertEqual(rec["outage_settlements"], 3)
            self.assertAlmostEqual(rec["outage_fund"], -0.15)
            self.assertAlmostEqual(rec["fund"], -0.25)
            self.assertAlmostEqual(rec["net"], d.nav.iloc[-1] - 1000)

    def test_reject_and_latency(self):
        a, s = tiny()
        s[0, :3] = 1
        a.rules[1, 1] = 100
        a.tape[4, 6, 3] = 999
        a.tape[7, 7, 3] = 0
        d, z = a.run(s, 60, stop=1, case=Scenario(delay=7), log=True)
        self.assertEqual(d.opened.sum(), 0)
        self.assertEqual(d.min_reject.sum(), 2)
        self.assertEqual(d.no_volume.sum(), 1)
        self.assertFalse(len(z))

    def test_partial_exposure_and_risk(self):
        a, s = tiny()
        s[0, :6] = -1
        s[0, 6:11] = 1
        s[1, :2] = 1
        a.mark[1, 0, 1] = 30.0
        d, z = a.run(s, 60, stop=2, log=True)
        self.assertEqual(d.opened.sum(), 8)
        self.assertEqual(d.capped.sum(), 3)
        self.assertEqual(d.busy.sum(), 2)
        self.assertLess(d.worst_two.min(), 0)
        self.assertLess(d.worst_one.min(), 0)
        self.assertGreater(d.worst_margin.min(), 0)
        self.assertAlmostEqual(
            d.worst_margin.min(), (1000 - 100 - 400 * 0.0012 - 500 * 0.05) / 1000
        )
        self.assertAlmostEqual(z.signed_qty.abs().sum(), 80.0)
        self.assertAlmostEqual(d.nav.iloc[-1], 999.04)

    def test_no_current_volume_selection(self):
        a, s = tiny()
        s[0, :6] = 1
        a.tape[1, 2, 3] = 0
        d, z = a.run(s, 15, stop=1, log=True)
        self.assertEqual(list(z[z.action == 1].row), [4, 7, 10])
        self.assertEqual(d.capped.sum(), 2)
        self.assertEqual(d.opened.sum(), 3)

    def test_external_reconstruction(self):
        from accounting import reconstruct
        from types import SimpleNamespace
        import pandas as pd

        a, s = tiny()
        a.z = SimpleNamespace(symbol=pd.Series(a.info[:, 1].astype(str)))
        s[0, :4] = -1
        s[0, 4:7] = 1
        s[95, 1] = 1
        a.fund[2, 0] = [0.001, 15]
        a.fund[1, 1] = [-0.001, 0]
        a.tape[4, 62:64, 3] = 500
        a.mark[1, 6, 1] = 12
        a.mark[4, 6, 1] = 14
        a.mark[7, 6, 1] = 15
        d, z = a.run(s, 60, stop=2, log=True)
        ep, val = reconstruct(a, s, 60, 0, 2, Scenario(), d, z)
        self.assertEqual(len(ep), 8)
        self.assertLess(val["nav_diff"], 1e-8)
        self.assertLess(val["stress_diff"], 1e-10)
        corrupt = z.copy()
        corrupt.loc[0, "execution"] += 0.01
        with self.assertRaises(AssertionError):
            reconstruct(a, s, 60, 0, 2, Scenario(), d, corrupt)

    def test_auto_close_before_stale_prices_and_hourly_funding(self):
        from accounting import reconstruct
        from clock_audit import replay, compare, CHECKS, COLUMNS
        from types import SimpleNamespace
        import pandas as pd

        for finish in (30, 60):
            a, s = tiny()
            a.z = SimpleNamespace(symbol=pd.Series(a.info[:, 1].astype(str)))
            a.hours = np.full((len(a.info), 2), np.iinfo("i4").max, dtype="i4")
            a.hours[1] = [15, finish]
            s[0, 0] = 1
            s[0, 1] = -1
            s[5, 0] = (
                1  # already expired, C++ and both independent auditors must reject
            )
            a.fund[1, 1] = [0.02, 0]
            a.fund[4, 1] = [0.01, 0]
            a.mark[1, finish // 5 - 1, 3] = 9.5
            a.mark[1, finish // 5 :, :] = 25.0
            d, z = a.run(s, 60, stop=2, log=True)
            out, obs = replay(a, s, 60, 0, 2)
            self.assertLess(compare(d, out, CHECKS, 60), 1e-8)
            self.assertLess(compare(z, obs, COLUMNS, 60), 1e-8)
            ep, stats = reconstruct(a, s, 60, 0, 2, Scenario(), d, z)
            self.assertEqual(list(z.action), [1, 1, 4, 3, 2])
            self.assertEqual(z.iloc[2].minute, finish)
            self.assertAlmostEqual(z.iloc[2].execution, 9.5)
            self.assertAlmostEqual(d.penalty.sum(), 9.5 * 5 * 0.05)
            self.assertEqual(len(ep), 2)
            self.assertLess(stats["stress_diff"], 1e-9)
            self.assertLess(stats["nav_diff"], 1e-9)

    def test_restriction_is_forward_only_and_does_not_change_raw_ranks(self):
        from notices import eligible

        raw = np.ones((96, 2), dtype=np.int8)
        # A late announcement becomes usable at 08:15. Positions submitted
        # at 08:00 cannot be canceled retroactively even for a 4h horizon.
        slots = np.arange(33, 96)
        restrictions = [(slots, np.zeros_like(slots), 510)]
        x = eligible(raw, 240, restrictions)
        self.assertTrue((raw == 1).all() and (x[:33, :] == 1).all())
        self.assertTrue((x[:, 1] == 1).all() and (x[33:, 0] == 0).all())
        slots = np.arange(96)
        advance = [(slots, np.zeros_like(slots), 510)]
        x = eligible(raw, 60, advance)
        self.assertEqual(x[29, 0], 1)  # 07:15 + 7 min + 1h = 08:22
        self.assertEqual(x[30, 0], 0)  # 07:30 + 7 min + 1h = 08:37

    def test_named_contract_only(self):
        import pandas as pd
        from notices import exchange_times

        z = pd.DataFrame({"symbol": ["A@", "A", "B"]})
        terms = pd.DataFrame(
            dict(
                symbol=["A@"],
                restrict_from=[pd.Timestamp("2021-01-01 08:30")],
                settlement=[pd.Timestamp("2021-01-01 09:00")],
            )
        )
        h = exchange_times(z, terms)
        self.assertEqual(h[0].tolist(), [510, 540])
        self.assertTrue((h[1:, :] > 1_000_000_000).all())

    def test_expired_contract_and_continuing_risk(self):
        from accounting import reconstruct
        from types import SimpleNamespace
        import pandas as pd

        a, s = tiny()
        a.z = SimpleNamespace(symbol=pd.Series(a.info[:, 1].astype(str)))
        s[95, 0] = 1
        s[95, 1] = -1
        # The next row is not a continuation of the old listing.
        a.info[2, 1] = 98
        a.mark[5, 0, 1] = 14
        a.fund[5, 0] = [0.001, 2]
        d, z = a.run(s, 60, stop=2, log=True)
        self.assertEqual(list(z.action), [1, 1, 4, 3, 2])
        ep, val = reconstruct(a, s, 60, 0, 2, Scenario(), d, z)
        self.assertEqual(int(ep.terminal.sum()), 1)
        self.assertAlmostEqual(d.penalty.sum(), 2.5)
        self.assertLess(val["stress_diff"], 1e-10)
        self.assertLess(val["nav_diff"], 1e-10)

    def test_price_benchmarks_do_not_change_first_request(self):
        a, s = tiny()
        s[0, 0] = 1
        a.tape[1, 2, :2] = [10.0, 10.5]
        a.tape[1, 62, :2] = [11.0, 11.3]
        for case, profit in [
            (Scenario(bps=0), 2.5),
            (Scenario(bps=0, first_print=True), 5.0),
            (Scenario(bps=0, vwap_only=True), 4.0),
        ]:
            d, z = a.run(s, 60, stop=2, case=case, log=True)
            self.assertAlmostEqual(d.nav.iloc[-1] - 1000, profit)
            self.assertAlmostEqual(z.iloc[0].request, 5.0)
        with self.assertRaises(AssertionError):
            a.run(s, 60, stop=2, case=Scenario(first_print=True, vwap_only=True))

    def test_drawdown_can_disable_new_orders(self):
        a, s = tiny()
        s[0, :3] = -1
        for row in (1, 4, 7):
            a.tape[row, 62, :3] = 45.0
            a.mark[row, 12, 1] = 45.0
        s[5, 3] = 1
        d, z = a.run(s, 60, stop=2, log=True)
        self.assertLess(d.nav.iloc[-1], 500.0)
        self.assertEqual(len(z), 6)
        self.assertEqual(d.min_reject.sum(), 1)
        self.assertEqual(d.nav.iloc[-1], d.nav.iloc[0])


class DiagnosticsTests(unittest.TestCase):
    def test_passive_capacity_and_held_quantity(self):
        from passive import passive_exit, decision, single_lot
        from panel import VOLUME
        from types import SimpleNamespace
        import pandas as pd

        a, _ = tiny()
        b = SimpleNamespace(valid=True, reject=False, queue=True)
        quote = [0.0, 10.0, 100.0, 10.1, 100.0]
        a.tape[1, 2, VOLUME] = 2000
        available = decision(
            True, b, quote, 1, 2, 1.0, 25.0, a.tape[1, 1], a.tape[1, 2]
        )
        self.assertEqual(available, ("fill", 5, 2, 10.0))
        a.fund[1, 1] = [0.01, 0.0]
        a.tape[1, 62, VOLUME] = 1000
        a.tape[1, 63, :2] = [12.0, 11.0]
        x = passive_exit(a.tape, a.mark, a.fund, 1, 1, 10.0, 1.0, 2, 2, 60)
        self.assertEqual(x["retry"], 1)
        self.assertAlmostEqual(x["net"], 1.0 - 0.2 - 0.0002 * 20 - 0.0012 * 21)
        b.reject = True
        self.assertEqual(
            decision(True, b, quote, 1, 2, 1.0, 25.0, a.tape[1, 1], a.tape[1, 2])[0],
            "post_reject",
        )
        orders = pd.DataFrame(
            dict(
                day=[1] * 4,
                rank=[6] * 4,
                minute=[2, 62, 77, 137],
                retry=[0, 0, 1, 0],
                net=[-1, 12, -2, 45],
            )
        )
        self.assertEqual(single_lot(orders, 60), (2, -3.0))

    def test_official_calendar_dst_and_conflicts(self):
        from macro import parse_clock
        import pandas as pd

        for date, name, h in [
            ("2026-01-09", "January 9, 2026", 13),
            ("2026-07-02", "July 2, 2026", 12),
        ]:
            text = "Transmission is embargoed until 8:30 a.m. (ET) " + name
            utc, status = parse_clock(text, pd.Timestamp(date))
            self.assertEqual(status, "confirmed")
            self.assertEqual((utc.hour, utc.minute), (h, 30))
            self.assertEqual(
                parse_clock(text, pd.Timestamp("2025-01-01"))[1], "date_conflict"
            )

    def test_paired_days_are_conditional(self):
        import pandas as pd
        from mechanisms import matched_intervals
        from signals import LATE
        from panel import D

        y = pd.DataFrame(
            [
                dict(day=d, case=f"c{i}", selected=4 + i, other=2, difference=2 + i)
                for i in range(5)
                for d in range(LATE, D, 30)
            ]
        )
        intervals = matched_intervals(y)
        self.assertEqual(len(intervals), 20)
        self.assertTrue(intervals.family.eq(10).all())
        self.assertTrue(intervals.degenerate.all())
        for row in intervals.itertuples():
            expected = int(row.case[1:]) + (4 if row.metric == "selected" else 2)
            self.assertAlmostEqual(row.point, expected)
            self.assertAlmostEqual(row.simultaneous_low, expected)
            self.assertAlmostEqual(row.simultaneous_high, expected)

    def test_fixed_turnover_hurdle(self):
        from economics import hurdle

        nav = np.full(365, 900.0)
        turn = np.zeros(365)
        turn[0] = 100.0
        self.assertAlmostEqual(hurdle(nav, turn, 0), 10000.0)
        self.assertAlmostEqual(hurdle(nav, turn, 0.5), 60000.0)
        self.assertAlmostEqual(hurdle(nav, turn, 1), 110000.0)
        self.assertTrue(np.isnan(hurdle(nav, np.zeros(365), 0.5)))
        self.assertEqual(hurdle([1000], [0], 0), 0.0)
        # For a fixed 2x daily turnover this is a constant daily return.
        b = hurdle(np.full(365, 1000.0), np.full(365, 2000.0), 1)
        self.assertAlmostEqual((1 + 2 * b / 10000) ** 365, 2.0)

    def test_block_calendar(self):
        from inference import block_sums

        v = np.arange(100, dtype=float)
        x = np.column_stack([v, 2 * v, np.ones_like(v)])
        for k in (1, 9, 90, 100):
            y = block_sums(x, k, nboot=21)
            np.testing.assert_array_equal(y[:, 2], 100)
            np.testing.assert_array_equal(y[:, 1], 2 * y[:, 0])
            if k == len(x):
                np.testing.assert_array_equal(y[:, 0], v.sum())

    def test_conflicting_trade_ids_are_not_assigned_side(self):
        from repair import from_prints
        from io import BytesIO
        import zipfile

        stream = BytesIO()
        data = (
            "id,price,qty,quote_qty,time,is_buyer_maker\n"
            "15,2,1,2,1609459201000,true\n"
            "16,4,3,12,1609459271000,false\n"
            "16,3,3,9,1609459211000,true\n"
            "18,4,5,20,1609459212000,false\n"
            "18,4,5,20,1609459212000,false\n"
        )
        with zipfile.ZipFile(stream, "w") as f:
            f.writestr("prints.csv", data)
        stats = {}
        v = from_prints(stream, "2021-01-01", stats)
        self.assertEqual(stats["conflict_rows"], 2)
        self.assertEqual(stats["identical"], 1)
        self.assertEqual(stats["missing_ids"], 1)
        self.assertEqual(stats["largest_reversal_ms"], 60000)
        np.testing.assert_array_equal(v[0], [2, 4, 2, 4, 6, 22, 2, 5, 20])
        self.assertTrue(np.isnan(v[1]).all())
        with self.assertRaises(AssertionError):
            from_prints(stream, "2021-01-01")

    def test_headline_partial_and_retry(self):
        import pandas as pd
        from headline_capacity import ticket

        m = pd.DataFrame(
            dict(
                volume=np.full(25, 5000.0),
                open=10.0,
                vwap=10.0,
                close=10.0,
                rate=np.nan,
                settle=10.0,
            )
        )
        m.loc[2, "volume"] = 3000.0
        m.loc[17, "volume"] = 1000.0
        m.loc[18, "volume"] = 6000.0
        m.loc[18, "rate"] = 0.05
        m.loc[18:, "open"] = 11.0
        m.loc[18:, "vwap"] = 11.0
        z = ticket(m, 2, 15, -1, 1.0)
        self.assertTrue(z["partial"])
        self.assertEqual(z["entry"], 30.0)
        self.assertEqual(z["retry"], 2)
        self.assertAlmostEqual(z["pnl"], -2 + 1 - 0.0012 * 62)
        m.loc[1, "volume"] = 2400.0
        self.assertEqual(ticket(m, 2, 15, -1, 1.0)["status"], "minimum")


class FeatureTests(unittest.TestCase):
    def test_before_grid(self):
        a = np.full((4 * 288, 8), 10.0)
        a[:, Q] = 100.0
        a[:, B] = 60.0
        a[:, ACTIVE] = 5.0
        a[:, V] = 25.0
        a[575, C] = 12.0
        a[576:] = np.nan
        x = ratios(a, np.array([576]), 0)
        self.assertAlmostEqual(x["r15"][0, 0], 0.2)
        self.assertAlmostEqual(x["v"][0, 0], 1.0)
        self.assertAlmostEqual(x["i60"][0, 0], 0.2)
        self.assertTrue(np.isnan(x["i60"][0, 1]))
        self.assertAlmostEqual(ratios(a, np.array([576]), 2)[0][0, 0], 0.0)

    def test_settlement_milliseconds(self):
        a = np.full((1, 24, 2), np.nan)
        a[0, 0] = [0.01, 0]
        a[0, 1] = [0.03, 1]
        x = settlement(a, np.array([0]))
        self.assertEqual(list(np.flatnonzero(np.isfinite(x[0]))), [1, 6])

    def test_sort_and_filter(self):
        score = np.tile(np.arange(36, dtype=float), (17, 1))
        score[16] = 0
        w = cross(score)
        self.assertEqual(np.count_nonzero(w), 6)
        self.assertTrue((w[0, :3] == -1).all())
        self.assertTrue((w[0, -3:] == 1).all())
        self.assertFalse(np.any(w[16]))
        q = oi_classes(
            dict(
                oi_ret=np.array([0.02, -0.02, 0.04]),
                oi_v=np.array([5, 4, 4]),
                oi_chg=np.array([0.015, -0.02, np.nan]),
            )
        )
        np.testing.assert_array_equal(q["DROP"], [0, 1, 0])
        np.testing.assert_array_equal(q["BUILD"], [1, 0, 0])

    def test_bad_oi_time_does_not_spill_into_next_hour(self):
        raw = b"".join(
            b"2024-01-01 " + part + b":00,X,7,0\n"
            for part in (b"00:60", b"24:00", b"12:3x", b"01:04", b"-1:55", b"01:00")
        )
        x, log = parse(raw, "2024-01-01", "X")
        self.assertEqual((log["badtime"], log["duplicates"], log["usable"]), (5, 0, 1))
        self.assertEqual(x[12], 7)

    def test_duplicate_oi(self):
        b = b"2024-01-01 01:00:00,A,9,0\n2024-01-01 00:00:00,A,5,0\n2024-01-01 01:00:00,A,8,0\n"
        x, r = parse(b, "2024-01-01", "A")
        self.assertEqual((r["duplicates"], r["conflicts"], r["disordered"]), (1, 1, 1))
        self.assertTrue(np.isnan(x[12]))
        self.assertEqual(x[0], 5)

    def test_resolution(self):
        x = np.tile([10.0, 11.0, 9.0, 10.0, 1.5, 15.0, 3.0, 1.0, 10.0], (1, 1440, 1))
        m, f, g = minute_to_five(x)
        self.assertEqual(g[0], 0.5)
        self.assertEqual(m[0, 1, 1], 10.0)
        self.assertEqual(f[0, 1, Q], 75.0)
        x[0, 9] = np.nan
        self.assertTrue(np.isnan(minute_to_five(x)[1][0, 1, Q]))

    def test_titles(self):
        self.assertEqual(
            matches("Binance Will List Foo (XYZ) and Bar (DEF)"),
            ("list", ["XYZ", "DEF"]),
        )
        self.assertEqual(
            matches("Binance Will Delist AAA and BBB on 2022-05-04"),
            ("delist", ["AAA", "BBB"]),
        )
        self.assertFalse(matches("Binance Will Delist Margin Pairs on 2022-05-04")[1])


class OrderAuditTests(unittest.TestCase):
    def test_clock_refuses_late_input(self):
        from clock_audit import replay

        a, s = tiny()
        s[0, 0] = 1
        a.tape[1, 1, 3] = 2100
        base, z = replay(a, s, 60, 0, 2)
        self.assertEqual(len(z), 0)  # too little last-minute volume
        buffered, e = replay(a, s, 60, 0, 2, "buffered")
        self.assertEqual(e.iloc[0].request, 5.0)
        self.assertEqual(e.iloc[0].signed_qty, 2.1)
        self.assertEqual(buffered.below_after_fill.sum(), 1)
        strict, rejected = replay(a, s, 60, 0, 2, "strict_fill")
        self.assertEqual(strict.submitted.sum(), 1)
        self.assertEqual(len(rejected), 0)

    def test_two_engines_with_inventory(self):
        from clock_audit import replay, compare, CHECKS, COLUMNS

        a, s = tiny()
        rng = np.random.default_rng(128)
        s[:, :12] = rng.choice([-1, 0, 1], (len(s), 12), p=[0.12, 0.76, 0.12])
        a.tape[:, :, 3] = rng.uniform(100, 11000, size=a.tape.shape[:2])
        a.tape[:, :, 0] = rng.uniform(9.8, 10.2, size=a.tape.shape[:2])
        a.mark[:, :, 3] = rng.uniform(9.8, 10.2, size=a.mark.shape[:2])
        a.fund[:, ::4, 0] = 0.0002
        a.fund[:, ::4, 1] = 1.0
        a.ranks[1] = np.roll(a.ranks[1], 3)
        for minutes in (15, 60, 240):
            d, z = a.run(s, minutes, stop=2, log=True)
            out, obs = replay(a, s, minutes, 0, 2)
            self.assertLess(compare(d, out, CHECKS, minutes), 1e-8)
            self.assertLess(compare(z, obs, COLUMNS, minutes), 1e-8)

    def test_taker_fill_then_fallback(self):
        from arrival import ticket

        a, s = tiny()
        snap = np.tile([0.0, 10.0, 10.0, 10.1, 10.0], (4, 96, 1))
        good = np.ones((4, 96), dtype=bool)
        snap[1, 1] = [0.0, 11.0, 2.0, 11.1, 10.0]

        def take(d):
            return ticket(a.tape, a.mark, a.fund, 1, 1, 2, 15, 0.1, 25.0, d, snap, good)

        z = take(1.0)
        self.assertEqual(z["quote_exit"], 22.0)
        self.assertEqual(z["retry"], 1)
        self.assertEqual(z["fallback"], 30.0)
        self.assertAlmostEqual(z["net"], 1.5 - (50.5 + 22) * 0.0005 - 30 * 0.0012)
        self.assertAlmostEqual(z["modeled"], -0.12)
        self.assertEqual(take(0.5)["fallback"], 40.0)
        # A missing future quote must never disqualify an actual entry.
        good[1, 1] = False
        self.assertEqual(take(1.0)["entry"], z["entry"])
        self.assertEqual(take(1.0)["fallback"], 50.0)
        good[0, 0] = False
        self.assertEqual(take(1.0)["entry"], 0.0)

    def test_taker_short_direction(self):
        from arrival import ticket

        a, s = tiny()
        snap = np.tile([0.0, 9.9, 10.0, 10.0, 10.0], (4, 96, 1))
        good = np.ones((4, 96), dtype=bool)
        snap[1, 4] = [0.0, 9.0, 10.0, 9.1, 10.0]
        a.fund[1, 1, 0] = 0.001
        v = ticket(a.tape, a.mark, a.fund, 1, -1, 2, 60, 0.1, 25.0, 1.0, snap, good)
        self.assertAlmostEqual(v["net"], 4 + 0.05 - 0.0005 * (49.5 + 45.5))
        self.assertAlmostEqual(v["funding"], 0.05)
        self.assertEqual(v["retry"], 0)


class MembershipTests(unittest.TestCase):
    def test_settlement_days_never_choose_between_rates(self):
        from unittest.mock import patch
        from pathlib import Path
        from membership import presence
        from panel import funding

        # A stock perpetual can have two distinct settlements in one hour.
        # The audit needs only a boolean flag for the entire UTC day.
        body = (
            b"calc_time,funding_interval_hours,last_funding_rate\n"
            b"1780531200001,1,0\n"
            b"1780531200007,1,-0.001168\n"
            b"1780531200007,1,-0.001168\n"
        )
        rows = []
        days = presence(body, "XUSDT", "2026-06", rows)
        self.assertEqual(len(days), 30)
        self.assertEqual(list(np.flatnonzero(days)), [3])
        self.assertEqual(
            (rows[0]["rows"], rows[0]["distinct_ms"], rows[0]["distinct_rates"]),
            (2, 2, 2),
        )
        with (
            patch("panel.location", return_value=(Path(__file__), None)),
            patch("panel.csvzip", return_value=body),
        ):
            with self.assertRaises(AssertionError):
                funding("XUSDT", "2026-06")

    def test_settlement_day_rejects_bad_record(self):
        from membership import presence

        for data in (
            b"1780531200001,1,nan\n",
            b"1780531200001,1,-1.02\n",
            b"1780531800001,1,0\n",
            b"1780531200001000,1,0\n",
        ):
            with self.assertRaises(AssertionError):
                presence(data, "XUSDT", "2026-06", [])

    def test_only_past_availability(self):
        import pandas as pd
        from membership import valid_days

        quote = pd.DataFrame({"TEST": np.full(106, 6e6)})
        buys = quote / 2
        buys.iloc[90] = 6.1e6  # invalid, should drop out of the window after day 103
        good, old, med = valid_days(quote, buys, quote)
        self.assertFalse(old.iloc[88, 0])
        self.assertTrue(old.iloc[89, 0] and good.iloc[89, 0])
        self.assertFalse(good.iloc[90:104, 0].any())
        self.assertTrue(good.iloc[104, 0])
        self.assertTrue(np.isnan(med.iloc[28, 0]))
        self.assertEqual(med.iloc[29, 0], 6e6)
        self.assertTrue(valid_days(quote, 0 * quote, quote)[0].iloc[89, 0])
        self.assertTrue(valid_days(quote, quote, quote)[0].iloc[89, 0])

    def test_funding_span(self):
        import pandas as pd
        from membership import funding_keys

        frame = pd.DataFrame(
            {
                "pair": ["XUSDT", "XUSDT"],
                "signal": pd.to_datetime(["2024-03-06", "2024-03-07"]),
            }
        )
        self.assertEqual(
            funding_keys(frame), [("2024-02", "XUSDT"), ("2024-03", "XUSDT")]
        )

    def test_relisting_not_previous_issuer(self):
        import pandas as pd
        from lineage import membership
        from panel import CAL

        fills = pd.DataFrame(
            {"symbol": ["FOO@", "FOO"], "start": [1439, 1441], "end": [1444, 1450]}
        )
        pool = pd.DataFrame(
            {"symbol": ["FOO@", "FOO"], "rank": [1, 1], "execution": CAL[:2]}
        )
        x = membership(fills, pool)
        self.assertEqual(list(x.last36), [False, True])
        self.assertEqual(list(x.outside_at_exit), [True, False])
        self.assertEqual(list(x.old_listing), [True, False])

    def test_daily_boundaries(self):
        from unittest.mock import patch
        from panel import raw_bars
        from pathlib import Path
        from tempfile import TemporaryDirectory
        import zipfile
        import pandas as pd

        t = pd.Timestamp("2024-02-01").value // 1000000
        with TemporaryDirectory() as d:
            f = Path(d) / "daily.zip"
            with zipfile.ZipFile(f, "w") as archive:
                a = [
                    f"{t + d * 86400000},10,12,9,10,5,{t + (d + 1) * 86400000 - (1 if d != 3 else 2)},50,5,2,20,0"
                    for d in [28, 0, 3, 4, 4]
                ]
                a.append(a[-1].replace(",50,5,", ",51,5,"))
                archive.writestr("daily.csv", "\n".join(a))
            with patch("panel.location", return_value=(f, "")):
                x, log = raw_bars("d1", "TESTUSDT", "2024-02")
        self.assertEqual(x.shape, (29, 1, 9))
        self.assertEqual(
            (log["invalid"], log["duplicates"], log["conflicts"], log["disorder"]),
            (1, 1, 2, 1),
        )
        self.assertEqual(list(np.flatnonzero(np.isfinite(x[:, 0, 5]))), [0, 28])

    def test_api_reported_amount_must_fit_candle(self):
        from daily_check import valid_raw
        from panel import DAY

        x = np.tile([0, 10, 12, 9, 10, 5, DAY - 1, 50, 5, 2, 20, 0], (9, 1)).astype(
            float
        )
        for i, (j, bad) in enumerate(
            [(6, DAY), (8, 0), (7, 61), (10, 25), (9, 6), (10, float("nan")), (2, 9)], 1
        ):
            x[i, j] = bad
        x[-1, [5, 7, 8, 9, 10]] = 0
        self.assertEqual(list(valid_raw(x)), [True] + [False] * 7 + [True])

    def test_recovered_quotes_require_compatible_timestamp_and_source(self):
        import pandas as pd
        from rank_check import older_corrections
        from membership import DAYS

        base = np.full((5, 1, 3), 1.0)
        base[4, 0, 2] = np.nan
        records = pd.DataFrame(
            dict(
                day=DAYS[:5],
                pair="X",
                quote=21,
                buy=9,
                close=5,
                old_match=[1, 0, 1, 1, 1],
                backward_ids=[0, 0, 1, 0, 0],
                earlier_time=[0, 0, 0, 1, 0],
            )
        )
        x = older_corrections(records, pd.Index(["X"]), base)
        np.testing.assert_array_equal(
            x[:, 0], [[21, 9, 1], [1, 1, 1], [1, 1, 1], [1, 1, 1], [21, 9, 5]]
        )
        self.assertTrue(np.isnan(base[4, 0, 2]))

    def test_overlapping_rank_windows(self):
        import pandas as pd
        from daily_check import dates
        from membership import DAYS

        a = pd.DataFrame(dict(signal=DAYS[[90, 91, 92]], pair=["X", "X", "Y"]))
        union = dates(a, pd.Index(["X", "Y"]))
        self.assertEqual(list(np.flatnonzero(union[:, 0])), list(range(1, 92)))
        self.assertEqual(list(np.flatnonzero(union[:, 1])), list(range(3, 93)))

    def test_no_exit_from_later_period(self):
        from unittest.mock import patch
        from tempfile import TemporaryDirectory
        from pathlib import Path
        import pandas as pd
        import eventstudy as ev

        # A first-minute 15-minute exit is already in a different year.
        k = ev.LATE * 96 - 1
        sig = np.zeros((ev.D * 96, N), dtype=np.int8)
        sig[k, 0] = 1
        fake = pd.DataFrame(
            [
                dict(
                    slot=k,
                    day=ev.LATE - 1,
                    end_day=ev.LATE,
                    side=1,
                    entry=True,
                    exit=True,
                    valid=True,
                    first_bp=25.0,
                    price_bp=20.0,
                    fund_bp=-1.0,
                    fees_bp=24.0,
                    net_bp=-5.0,
                    adverse_bp=-5.0,
                    cap50=True,
                )
            ]
        )
        with TemporaryDirectory() as d:
            root = Path(d)
            np.save(root / "signal_FLOW.npy", sig)
            with (
                patch.object(ev, "CACHE", root),
                patch.object(ev, "legs", return_value=fake),
                patch("builtins.print"),
            ):
                ev.events("FLOW")
            result = pd.read_parquet(root / "event_FLOW.parquet").query("side=='both'")
            days = pd.read_parquet(root / "eventday_FLOW.parquet")
        self.assertTrue(result.query("period=='whole'").valid.eq(1).all())
        self.assertTrue(result.query("period=='validation'").crosses_end.eq(1).all())
        self.assertTrue(result.query("period!='whole'").valid.eq(0).all())
        self.assertEqual(days.period.tolist(), ["whole"])


class PublishedInventoryTests(unittest.TestCase):
    key = ("FLOW", "whole")

    def test_long_and_short_cash(self):
        # A long buys 50 and sells 52. A short sells 50 and buys 48.
        for side in (-1, 1):
            turnover = 100 + side * 2
            fee = 0.0012 * turnover
            rec = dict(
                symbol="X",
                start=2,
                qty=side * 5,
                turnover=turnover,
                entry_usdt=50,
                fund=-0.2,
                cost=fee,
                net=1.8 - fee,
            )
            check_fill_cash(rec)
            for change in (dict(cost=0), dict(net=2 - fee), dict(qty=-side * 5)):
                with self.assertRaises(ValueError):
                    check_fill_cash({**rec, **change})

    def test_sides_and_exit_priority(self):
        both = [(2, 62, str(s * i), s) for s in (-1, 1) for i in range(1, 5)]
        trips = [(62, 122, "X", 1), (66, 126, "1", -1)] + both
        self.assertEqual(check_inventory(trips, self.key), (4, 4, 4))
        for s in (-1, 1):
            with self.assertRaisesRegex(ValueError, "side slots"):
                check_inventory(both + [(61, 121, "X", s)], self.key)

    def test_no_overlapping_or_immediate_reversal(self):
        first = (2, 68, "X", -1)
        for new in [(67, 127, "X", -1), (68, 128, "X", 1)]:
            with self.assertRaises(ValueError):
                check_inventory([new, first], self.key)

    def test_inventory_must_clear_before_reset(self):
        import datetime

        lo = (datetime.date(2024, 1, 1) - datetime.date(2021, 1, 1)).days * 1440
        hi = lo + 366 * 1440
        for invalid in [(lo - 1, lo + 59, "X", 1), (hi - 60, hi, "X", -1)]:
            with self.assertRaisesRegex(ValueError, "holding"):
                check_inventory([invalid], ("FLOW", "validation"))


if __name__ == "__main__":
    unittest.main()
