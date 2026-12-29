from datetime import date
import gzip
from pathlib import Path
import tempfile
from unittest import TestCase

import numpy as np
from arrival_data import MARKS, inspect, epoch_ms
from arrival_replay import (
    quality,
    settlements,
    M,
    N,
    opportunity,
    order_counts,
    views,
    DELAYS,
)


class Arrival(TestCase):
    def setUp(self):
        self.day = date(2021, 2, 1)
        self.t = epoch_ms(self.day) * 1000

    def scan(self, rows):
        with tempfile.TemporaryDirectory() as d:
            raw = Path(d) / "test.gz"
            with gzip.open(raw, "wt") as f:
                print(
                    "exchange,symbol,timestamp,local_timestamp,id,side,price,amount",
                    file=f,
                )
                for i, (t, u, side, px, size) in enumerate(rows):
                    print(
                        f"binance-futures,TEST,{self.t + t},{self.t + u},{i},{side},{px},{size}",
                        file=f,
                    )
            return inspect(raw, self.day)

    def test_deadline_and_receipt(self):
        x, r = self.scan(
            [
                (59000000, 60400000, "buy", 1, 5),
                (61000000, 61000000, "buy", 1, 2),
                (59500000, 61900001, "sell", 2, 4),
                (59600000, 182000000, "buy", 3, 6),
            ]
        )
        self.assertEqual(r["reversed"], 1)
        self.assertEqual(r["late"], 3)
        np.testing.assert_array_equal(x[0, :, 6], [0, 0, 1, 1, 1, 2, 2, 2, 3])
        self.assertEqual(x[0, MARKS.index(400), 3], 1.0)
        self.assertEqual(x[0, MARKS.index(1900), 3], 1.0)
        self.assertEqual(x[0, MARKS.index(9900), 3], 2.0)
        np.testing.assert_array_equal(x[0, -1], [1, 3, 1, 3, 15, 31, 3, 11, 23])
        self.assertEqual(x[1, 0, 6], 1.0)
        self.assertEqual(r["local_reverse"], 0)

    def test_missed_and_flipped(self):
        x, r = self.scan(
            [
                (30000, 80000, "buy", 2, 1),
                (56000000, 62200000, "sell", 3, 2),
                (60100000, 122000000, "sell", 7, 1),
                (86400000000, 86400000222, "buy", 1, 1),
            ]
        )
        self.assertEqual(r["outside"], 1)
        k = quality(x[:, MARKS.index(1900)], x[:, -1])
        self.assertEqual(
            (k["flow_target"], k["flow_missed"], k["flow_opposite"]), (2, 1, 1)
        )
        self.assertEqual(k["trend_missed"], 1)
        self.assertEqual(k["available"], 1)
        self.assertEqual(k["close_match"], 0)

    def test_settlement_boundary(self):
        fund = np.full((24, 2), np.nan)
        fund[1] = [0.001, 2000]
        mark = np.full((288, 4), 100.0)
        a = settlements(fund, mark, 2000)
        self.assertTrue(np.all(a[M == 45] == 0.1))
        self.assertTrue(np.all(a[M == 60] == 0))
        b = settlements(fund, mark, 500)
        self.assertTrue(np.all(b[M == 45] == 0))
        self.assertTrue(np.all(b[M == 60] == 0.1))
        mark[12, 0] = np.nan
        self.assertEqual(np.isnan(settlements(fund, mark, 2000)).sum(), 15)

    def test_quote_clock(self):
        a = np.zeros((1440, len(DELAYS), 6))
        slot = np.flatnonzero(DELAYS == 2000).item()
        a[:, slot, 0] = self.t + np.arange(1440) * 60000000 + 2000000
        a[:, slot, 2:] = [100, 5, 101, 6]
        a[3, slot, 0] -= 2000001
        (x, ok), (y, close) = views(a, self.day, 122000)
        self.assertFalse(ok[0])
        self.assertTrue(ok[1:].all())
        self.assertTrue(close.all())
        self.assertEqual(y[-1, 0], self.t + 1439 * 60000000 + 2000000)

    def test_opposing_side_depth_and_fees(self):
        a = np.tile([0, 0, 99.0, 4, 100.0, 4], (N, 1))
        b = np.tile([0, 0, 101.0, 4, 102.0, 4], (N, 1))
        ok = np.ones(N, dtype=bool)
        q = (a, ok), (b, ok)
        side = np.ones(N)
        side[1] = -1
        b[2, 3] = 2.0
        z = opportunity(np.full(N, 100.0), side, 0.01, 5.0, q, np.zeros(N))
        self.assertTrue(z["take"].all())
        self.assertEqual(z["both"].sum(), N - 1)
        self.assertAlmostEqual(z["net"][0], 100.0 - 5 * 2.01)
        self.assertAlmostEqual(z["net"][1], -3e4 / 99 - 5 * (1 + 102 / 99))
        s = order_counts(z, z, z)
        self.assertEqual(s["two_difference"], 0.0)
        self.assertEqual(s["official_same"], N - 1)
        self.assertEqual(s["official_lost"], 0)
        self.assertAlmostEqual(s["net"], s["price"] + s["funding"] - s["fee"])
