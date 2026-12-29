from __future__ import annotations

import unittest
from types import SimpleNamespace
import numpy as np
import pandas as pd

from live_timing import as_received, eligible, inspect, stats


class TestTiming(unittest.TestCase):
    def setUp(self):
        self.stamps = np.array([59000, 60500, 61000, 960500, 961000], dtype="i8")
        x = np.tile(np.array([100.0, 101.0, 102.0, 103.0, 104.0]), (5, 1))
        x[2] += 1
        x[3:] += 2
        q = np.full_like(x, 3.0)
        self.b = dict(rx=self.stamps, t=self.stamps, askp=x, askq=q, bidp=x - 1, bidq=q)
        self.t = np.array([60000])

    def test_receive(self):
        bar = pd.DataFrame(
            dict(open_ms=[0], recv=[61700], q=[350.0], Q=[101.0], c=[99.0], o=[101.0])
        )
        flow = pd.DataFrame(
            dict(
                T=[5000, 59810],
                recv=[5110, 60530],
                a=[1, 2],
                f=[2, 4],
                l=[3, 6],
                p=[101.0, 99.0],
                q=[1.0, 2.0],
                m=[0, 1],
            )
        )
        z = as_received(self.t, np.array([0]), bar, flow)
        self.assertEqual(z["early"][1]["flow"][0], 1)
        self.assertEqual(z["early"][1]["trend"][0], 0)
        self.assertEqual(z["two"][1]["flow"][0], -1)
        self.assertEqual(z["native"][0][0], 61700)
        self.assertEqual(z["minute"][1]["flow"][0], -1)
        bar.loc[0, "Q"] = 350.0
        w = as_received(self.t, np.array([0]), bar, flow)
        self.assertEqual(w["early"][1]["flow"][0], 1)
        self.assertEqual(w["two"][1]["flow"][0], 1)

    def test_pre_event(self):
        spec = SimpleNamespace(step=1.0, minqty=1.0, maxqty=10.0, minnotional=5.0)
        marks = pd.DataFrame(dict(recv=[57000, 59500], next=[20 * 60 * 1000, 60000]))
        qty, valid, count = eligible(self.t, np.array([0.0]), marks, self.b, spec)
        self.assertEqual(qty[0], 1.0)
        self.assertTrue(valid[0])
        self.assertEqual(count["near_funding"], 0)
        marks.loc[0, "next"] = 120000
        _, valid, count = eligible(self.t, np.array([0.0]), marks, self.b, spec)
        self.assertFalse(valid[0])
        self.assertEqual(count["near_funding"], 1)

    def test_arrive(self):
        def attempt(delay, side=1, qty=1):
            return inspect(
                self.b,
                np.arange(5),
                self.stamps,
                self.t + delay,
                np.array([True]),
                np.array([qty]),
                np.array([side]),
                0.5,
            )

        h, v = attempt(500)
        _, b = attempt(1050)
        self.assertEqual(v["entry"][0], 100.0)
        self.assertEqual(v["exit"][0], 101.0)
        self.assertAlmostEqual(v["net"][0], 89.95)
        self.assertEqual(h["pairs"], 1)
        k = stats(v, b, np.array([True]))
        self.assertAlmostEqual(k["entry_saved"], 10000.0 / 101)
        self.assertAlmostEqual(k["sum_difference"], 99.95)
        self.assertEqual(attempt(500, qty=10)[0]["small_entry"], 1)
        self.assertEqual(attempt(5100)[0]["stale_entry"], 1)
        self.assertEqual(stats(v, attempt(500, -1)[1], np.array([True]))["changed"], 1)
