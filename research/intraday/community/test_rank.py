"""Synthetic order lifecycle tests independent of archived prices."""

from types import SimpleNamespace
import unittest
import numpy as np
import pandas as pd

from rank_data import SEC, HOLD, RETRY
from rank_execution import (
    Event,
    batch,
    book,
    cell,
    decide,
    fill,
    prior_minute,
    schedule,
    START,
)
from rank_replay import envelope, overlap
from rank_proxy import replace_empty
from rank_execution import displayed_exit
from rank_checks import convert, obstruction, FLASH


class RankAccountTest(unittest.TestCase):
    def setUp(self):
        self.a = SimpleNamespace(
            tape=np.tile([10.0, 10.0, 10.0, 100000.0], (4, 1440, 1)),
            mark=np.tile([10.0, 15.0, 8.0, 11.0], (4, 288, 1)),
            direct=np.full((4, 24), np.nan),
            fund=np.full((4, 24, 2), np.nan),
            info=np.array([[d, 43] for d in range(4)]),
            hours=np.full((4, 2), 1440 * 4),
            rules=np.tile([0.1, 5.0, 100.0], (4, 1)),
        )
        self.tick = np.array([10.0, 11.0, 9.0, 100000.0])
        retry = np.tile([12.0, 13.0, 11.0, 100000.0], (RETRY, 1))
        self.e = Event(
            0, "A", 0, 0, 6, 1, 902, 0.1, 5.0, 100.0, 10.0, 100000.0, self.tick, retry
        )

    def test_preceding_minute_includes_observation_margin(self):
        self.assertEqual(
            [prior_minute(i) for i in [2, 10, 62, 122, 420]], [-1, -1, 0, 1, 5]
        )
        self.assertEqual(cell(self.a, 1, 1, 1439), (0, 1439))
        self.a.info[0, 1] = 17
        with self.assertRaises(ValueError):
            cell(self.a, 1, 1, 1439)

    def test_rounding_and_prior_volume(self):
        self.assertEqual(decide(self.e, 50.0), (50, ""))
        self.assertEqual(decide(self.e._replace(before=499.0), 50.0), (0, "too_small"))
        self.assertEqual(decide(self.e._replace(before=501.0), 50.0), (5, ""))
        self.assertEqual(decide(self.e._replace(cap=1.99), 50.0), (19, ""))
        self.assertEqual(decide(self.e._replace(ref=np.nan), 50.0)[1], "no_quote")
        self.assertEqual(decide(self.e._replace(step=0), 50.0)[1], "no_grid")

    def test_fee_and_adverse_sides(self):
        long, status = fill(self.a, self.e, 50, 50, START, "fee_only")
        self.assertEqual(status, "entered")
        self.assertAlmostEqual(long["pnl"], 10.0 - 0.0005 * 110.0)
        short, _ = fill(self.a, self.e._replace(side=-1), 50, 50, START, "fee_only")
        self.assertAlmostEqual(short["pnl"], -10.0 - 0.0005 * 110.0)
        for side in (-1, 1):
            normal, _ = fill(self.a, self.e._replace(side=side), 50, 50, START, "net")
            worst, _ = fill(
                self.a, self.e._replace(side=side), 50, 50, START, "adverse"
            )
            self.assertLess(worst["pnl"], normal["pnl"])
            self.assertGreater(worst["impact"], normal["impact"])
            self.assertAlmostEqual(
                worst["pnl"], worst["gross"] - worst["impact"] - worst["fees"]
            )

    def test_same_second_settlement_precedes_trades(self):
        self.a.fund[0, 1] = [0.02, 0.0]
        self.a.fund[0, 5] = [0.01, 0.0]
        e = self.e._replace(entry=3600)
        row, _ = fill(self.a, e, 50, 50, START, "frictionless")
        self.assertEqual((row["settlements"], row["proxies"]), (1, 1))
        self.assertAlmostEqual(row["funding"], -0.5)
        self.a.direct[0, 5] = 14
        row, _ = fill(self.a, e._replace(side=-1), 50, 50, START, "frictionless")
        self.assertEqual(row["proxies"], 0)
        self.assertAlmostEqual(row["funding"], 0.7)

    def test_partial_exit_reduces_next_funding(self):
        self.a.fund[0, 5] = [0.01, 1000.0]
        self.e.retry[0, 3] = 3000.0
        row, _ = fill(self.a, self.e._replace(entry=3600), 50, 50, START, "net")
        self.assertEqual(row["exit_fills"], 2)
        self.assertEqual(row["done"], 18001)
        self.assertAlmostEqual(row["funding"], -0.25)

    def test_five_minute_residue_is_visible(self):
        self.e.retry[:] = 0.0
        row, _ = fill(self.a, self.e, 50, 50, START, "frictionless")
        self.assertEqual(row["residual"], 50)
        self.assertLess(row["pnl"], 0)
        self.assertGreaterEqual(row["done"], self.e.entry + HOLD + RETRY)
        self.a.hours[0, 1] = (self.e.entry + HOLD + RETRY) // 60
        with self.assertRaises(ValueError):
            fill(self.a, self.e, 50, 50, START, "net")

    def test_margin_groups_same_short_before_two_largest(self):
        from rank_margin import concentration, levels

        b = np.array([1, 1, 1, 1, 2])
        sym = np.array([5, 2, 2, 3, 7])
        q = np.array([70, 30, 50, 45, 0])
        x, y, total, owner, same = concentration(b, sym, q, 3)
        self.assertEqual(
            (x[1], y[1], total[1], owner[1], same[1]), (80, 70, 195, 2, True)
        )
        self.assertEqual(concentration(b, sym, q * 0, 3)[2].sum(), 0)
        head, gap, cases = levels(
            np.full(3, 1000.0), np.array([0, 200, 0]), x, y, total
        )
        self.assertAlmostEqual(head[1], 990)
        self.assertAlmostEqual(gap[1], 990 / (1.05 * 80))
        self.assertAlmostEqual(cases["two"][1], 990 - 5.25 * 150)
        self.assertAlmostEqual(cases["all"][1], 990 - 2.1 * 195)
        self.assertTrue(np.isinf(gap[0]))

    def test_rank_budget_stays_inside_total(self):
        group = [self.e._replace(symbol=s, event=k) for k, s in enumerate("ABCD")]
        orders, count = batch(self.a, group, [], START, "net", allocation=(0.25, 0.75))
        self.assertEqual(len(orders), 3)
        self.assertEqual([x["budget"] for x in orders], [250] * 3)
        self.assertEqual(count["capped"], 1)
        self.assertEqual(sum(r["qty"] * r["ref"] for r in orders), 750)
        orders, count = batch(self.a, group, [], START, "net", allocation=(0.25, 0.58))
        self.assertEqual([x["budget"] for x in orders], [250, 250, 80])
        with self.assertRaises(AssertionError):
            batch(self.a, group, [], START, "net", allocation=(0.25, 1.1))

    def test_submission_precedes_capacity(self):
        group = [self.e._replace(symbol=s, event=k) for k, s in enumerate("ABCDE")]
        group[0] = group[0]._replace(tick=np.zeros(4))
        active, counts = batch(self.a, group, [], START, "net")
        self.assertEqual([p["symbol"] for p in active], ["B", "C", "D"])
        self.assertEqual(counts["capped"], 1)
        self.assertEqual(counts["no_print"], 1)
        self.assertEqual(active[0]["budget"], 50.0)

    def test_trade_on_same_exit_second_remains_busy(self):
        e = self.e
        events = [
            e,
            e._replace(entry=e.entry + HOLD, event=1),
            e._replace(entry=e.entry + HOLD + 900, event=2),
        ]
        df, nav, count, peak = book(self.a, events, 0, 1, "frictionless")
        self.assertEqual(list(df.event), [0, 2])
        self.assertEqual((peak, count["busy"]), (1, 1))
        self.assertEqual(df.prior_nav.tolist(), [1000.0, 1000.0])
        self.assertAlmostEqual(nav[0], 1020.0)
        self.assertAlmostEqual(envelope(self.a, df, nav, 0, 1).realized.sum(), 20.0)

    def test_midnight_position_is_not_settled_early(self):
        e = self.e._replace(entry=SEC - 3598)
        f = self.e._replace(event=1, symbol="B", entry=SEC + 2, row=1, day=1)
        self.a.fund[0, 23] = [0.01, 5000.0]
        self.a.fund[1, 0] = [0.03, 0.0]
        x, nav, count, peak = book(self.a, [e, f], 0, 2, "frictionless")
        self.assertEqual((count["entered"], peak), (2, 2))
        self.assertAlmostEqual(nav[0], 1004.5)
        self.assertAlmostEqual(x.prior_nav.iloc[1], 1004.5)
        self.assertAlmostEqual(nav[1], 1018.0)
        d = envelope(self.a, x, nav, 0, 2)
        self.assertEqual(d.realized.tolist(), [0.0, 18.0])
        self.assertTrue((d.low < d.nav).all())

    def test_no_entry_at_five_hour_cutoff(self):
        e = self.e._replace(entry=SEC - 5 * 3600 + 2)
        x, nav, status, peak = book(self.a, [e], 0, 1, "net")
        self.assertTrue(x.empty)
        self.assertEqual(sum(status.values()) + peak, 0)
        self.assertEqual(nav[0], START)

    def test_aggressor_points_in_the_direction_of_the_market_order(self):
        s = 902
        clock = np.r_[s, s + HOLD + np.arange(RETRY)]
        q = np.tile(
            [[5.0, 6.0, 4.0, 1.0], [6.0, 7.0, 5.0, 2.0], [4.0, 5.0, 3.0, 3.0]],
            (len(clock), 1, 1),
        )
        for side in (-1, 1):
            g = pd.DataFrame(
                [
                    dict(
                        anchor=900,
                        symbol="A",
                        day=0,
                        row=0,
                        signed=side,
                        rank=6,
                        event=9,
                    )
                ]
            )
            (e,) = schedule(self.a, g, {"A": (clock, q)}, "aggressor", 2)
            self.assertEqual(e.tick[0], 5 + side)
            self.assertEqual(e.retry[0, 0], 5 - side)

    def test_displayed_half_uses_one_opposing_level(self):
        quote = np.array([1.0, 2.0, 9.0, 8.0, 11.0, 6.0])
        e = self.e._replace(tick=quote, retry=np.tile(quote, (300, 1)))
        long = convert(e, 0.5)
        short = convert(e._replace(side=-1), 0.5)
        self.assertEqual(list(long.tick), [11.0, 11.0, 11.0, 3.0])
        self.assertEqual(list(short.tick), [9.0, 9.0, 9.0, 4.0])
        self.assertEqual(list(long.retry[0]), list(short.tick))
        r, _ = fill(self.a, long, 50, 50, 1000, "quote")
        self.assertEqual(r["units"], 30)
        self.assertAlmostEqual(r["opening"], 11 * 1.0001)
        self.assertAlmostEqual(r["closing"], 9 * 0.9999)

    def test_quote_retries_do_not_reuse_same_depth(self):
        q = np.array(
            [
                [10.0, 0.0, 0.0, 3.0],
                [10.0, 0.0, 0.0, 3.0],
                [10.0, 0.0, 0.0, 4.0],
                [0.0, 0.0, 0.0, 0.0],
                [10.0, 0.0, 0.0, 4.0],
                [9.0, 0.0, 0.0, 4.0],
            ]
        )
        left, v, w, done = displayed_exit(q, 9, 1.0)
        self.assertEqual((left, done), (1, [(0, 3), (2, 1), (5, 4)]))
        self.assertAlmostEqual(v, w)
        self.assertAlmostEqual(v * 9, 76)

    def test_exclusion_preserves_cross_day_inventory(self):
        z = pd.DataFrame(
            dict(
                day=[FLASH - 1, FLASH, FLASH + 2],
                done=np.array([FLASH, FLASH + 1, FLASH + 2]) * SEC,
                pnl=[-8, 3, 7],
            )
        )
        d = pd.DataFrame(dict(day=[FLASH, FLASH + 1], change=[-6, 1]))
        r = obstruction(z, d, {FLASH, FLASH + 1})
        self.assertEqual(
            (r["touched"], r["touched_pnl"], r["new_pnl"], r["flash_change"]),
            (2, -5, 3, -6),
        )

    def test_gap_proxy_reprices_only_the_missing_fraction(self):
        quote = np.array([1.0, 2.0, 9.0, 8.0, 11.0, 6.0])
        e = self.e._replace(tick=quote, retry=np.tile(quote, (300, 1)))
        b = convert(e, 0.5)
        b.retry[0] = [9, 9, 9, 1]
        b.retry[1:] = 0.0
        p = replace_empty(b, self.e)
        row, _ = fill(self.a, p, 30, 50, 1000, "quote")
        self.assertAlmostEqual(row["opening"], 11 * 1.0001)
        self.assertAlmostEqual(row["closing"], (9 * 0.9999 + 24 * 0.9997) / 3)
        self.assertAlmostEqual(row["trade_exit_weight"], 8)
        self.assertEqual(row["trade_entry"], 0)
        self.assertEqual(row["residual"], 0)
        self.assertAlmostEqual(
            row["fees"], 0.0005 * 3 * (row["opening"] + row["closing"])
        )

    def test_trade_substitute_cannot_reuse_depth_rules(self):
        quote = np.zeros(6)
        b = convert(self.e._replace(tick=quote, retry=np.tile(quote, (300, 1))), 0.5)
        self.e.retry[:, 3] = 1200.0
        p = replace_empty(b, self.e)
        row, _ = fill(self.a, p, 30, 50, 1000, "quote")
        self.assertEqual(row["trade_entry"], 1)
        self.assertEqual(row["exit_fills"], 3)
        self.assertAlmostEqual(row["opening"], 10 * 1.0003)
        self.assertAlmostEqual(row["closing"], 12 * 0.9997)
        self.assertAlmostEqual(row["trade_exit_weight"], 12)
        self.assertEqual(row["done"], self.e.entry + HOLD + 2)

    def test_pairing_preserves_unshared_cash(self):
        row, _ = fill(self.a, self.e, 50, 50, START, "net")
        common = dict(**row, lag=2, period="whole")
        x = pd.DataFrame(
            [
                dict(common, feed="aggregate"),
                dict(common, feed="raw"),
                dict(common, feed="raw", event=4),
                dict(common, feed="aggressor"),
            ]
        )
        y = overlap(x)
        self.assertEqual(y.same.to_list(), [1, 1])
        self.assertAlmostEqual(y.extra_b.iat[0], row["pnl"])
        self.assertAlmostEqual(y.extra_a.iat[1], row["pnl"])


if __name__ == "__main__":
    unittest.main()
