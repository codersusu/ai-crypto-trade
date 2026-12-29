"""Synthetic checks of threshold timing and conservative settlement."""

import subprocess
import unittest

import numpy as np
import pandas as pd
from cascade_first import first_cross, arrivals, select, START, DAY, RETRY
from first_data import unpack, targets, compile_tool, ORIGIN


class TestTrigger(unittest.TestCase):
    def test_down_then_reverse_keeps_original_direction(self):
        g = pd.DataFrame(
            dict(
                t=[1000, 1001, 2000, 900001, 900003, 900004],
                signed=[-124.0, -126.0, 560.0, 249.0, 1.0, -5.0],
                gross=1.0,
                volume=0.2,
            )
        )
        a = first_cross(g, 15, 250.0)
        self.assertEqual(list(a.stamp), [1001, 900003])
        self.assertEqual(list(a.side), [-1, 1])
        self.assertEqual(list(a.opposite_by_close), [True, False])
        self.assertEqual(list(a.lost_by_close), [False, True])

    def test_washout_still_suppresses(self):
        base = START * DAY
        t = np.array([base + 61 * 60000, base + 125 * 60000, base + 200 * 60000])
        g = pd.DataFrame(
            dict(
                slot=t // 900000,
                width=15,
                stamp=t,
                symbol="DOGE",
                lost_by_close=[True, False, False],
            )
        )
        a = select(g)
        self.assertEqual(len(a), 2)
        self.assertEqual(a.stamp.iloc[-1], t[-1])

    def test_rollover(self):
        x = pd.DataFrame(dict(symbol="A", stamp=[86398001], close=[86400]))
        r = arrivals(x)
        self.assertEqual(r["2"].iat[0], 86401)
        self.assertEqual(r["bar"].iat[0], 86460)
        [(s, day, idx)] = list(targets(x))
        self.assertEqual((s, day), ("A", 1))
        self.assertEqual(idx[0], 1)
        self.assertEqual(idx[-1], 119 + 240 * 60 + RETRY - 1)

    def test_small_px(self):
        t = ORIGIN
        raw = (
            "agg_trade_id,price,quantity,first,last,T,m\n"
            f"11,0.00012345,20000,1,3,{t},true\n"
            f"12,0.00012344,10,4,4,{t + 900},false\n"
            f"14,1,2,6,9,{t + 86400000 - 1},true\n"
            f"15,1,2,10,11,{t + 86400000},true\n"
        )
        out = subprocess.run(
            [compile_tool("firstscan"), str(t)],
            input=raw.encode(),
            capture_output=True,
            check=True,
        )
        a, c = unpack(out.stdout)
        self.assertEqual(
            (c["rows"], c["gaps"], c["trade_gaps"], c["post"]), (4, 1, 1, 1)
        )
        self.assertAlmostEqual(a[0, 0], 0.00012345, places=11)
        self.assertAlmostEqual(a[0, 2], 0.00012344, places=11)
        self.assertAlmostEqual(a[0, 3], 0.00012345 * 20000 + 0.00012344 * 10)
        self.assertTrue((a[-1] == [1.0, 1.0, 1.0, 2.0]).all())


class TestMoney(unittest.TestCase):
    def test_partial_and_funding(self):
        from types import SimpleNamespace
        from first_replay import exits, settlement

        ticks = np.zeros((4, 4))
        ticks[0] = [100, 103, 99, 30200]
        ticks[2] = [110, 111, 101, 99000]
        left, px, worst, done = exits(5, 1, 1, ticks)
        self.assertEqual((left, px, worst, done), (0, 104, 99.8, [(0, 3), (2, 2)]))
        a = SimpleNamespace(
            info=np.array([[0, 1]]),
            fund=np.full((1, 24, 2), np.nan),
            direct=np.full((1, 24), 102.0),
        )
        a.fund[0, 1] = [0.001, 900]
        charge, n, p = settlement(a, 0, 0, 3000, 3599, 5, done)
        self.assertEqual((n, p), (1, 0))
        self.assertAlmostEqual(charge, -0.102 * 2 / 5)
        self.assertEqual(settlement(a, 0, 0, 3600, 7200, 5, done), (0, 0, 0))
        self.assertAlmostEqual(settlement(a, 0, 0, 100, 3600, 5, done)[0], -0.102)
        self.assertEqual(exits(999, 1, -1, ticks)[0], 999 - 3 - 9)

    def test_cost_sign_and_equity(self):
        from first_replay import effects

        for direction in (1, -1):
            p = effects(direction, 10, 10, 10 + direction, 10 - direction, -0.01, 3)
            self.assertAlmostEqual(p["frictionless"], -direction * 10)
            self.assertAlmostEqual(p["net"], -16 - direction * 10)
            self.assertLess(p["adverse"], p["net"])
            self.assertLess(p["stress"], p["net"])
            self.assertGreater(p["fee_only"], p["net"])
            self.assertEqual(p["gross"], 0)

    def test_matching(self):
        from first_replay import sampling

        df = sampling(
            [10, 10, 11],
            dict(p=[1.0, 2.0, 3.0]),
            10,
            12,
            np.array([[0.5, 0.5], [0.5, 0.5]]),
        )
        self.assertEqual(df, dict(p_low=2.0, p_high=2.0))
