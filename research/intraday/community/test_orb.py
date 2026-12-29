"""Clock, exchange units, settlement and trade provenance tests. No network."""

from __future__ import annotations

from datetime import date
import io
import subprocess
import unittest
import numpy as np
import pandas as pd

from orb_replay import events, FIRST, WARM, schedule, scenarios, periods
from orb_markets import settlements, price_scale
from recipes import W
from bars import collapse
from quotes import compile_tool, epoch_ms
from bybit_data import constituents
from uncertainty import logret


def minute(ts):
    return int((pd.Timestamp(ts) - pd.Timestamp(FIRST)) // pd.Timedelta(minutes=1))


class OrbTests(unittest.TestCase):
    def frame(self):
        n = (date(2024, 11, 8) - FIRST).days * 1440
        return collapse(np.full((W + n, 9), 10.0), 15)

    def test_summer_time(self):
        b = self.frame()
        t = events(b, unconditional=True).tickets[:, 0]
        for ts in [
            "2024-03-08 15:00",
            "2024-03-11 14:00",
            "2024-11-01 14:00",
            "2024-11-04 15:00",
        ]:
            self.assertIn(minute(ts), t)
        for ts in ["2024-03-11 15:00", "2024-03-10 14:00", "2024-07-04 14:00"]:
            self.assertNotIn(minute(ts), t)

    def test_time_bounds_and_known_data(self):
        b = self.frame()
        j = (minute("2024-03-11 13:30") + W) // 15
        b.loc[j, "low"] = 8
        b.loc[[j + 1, j + 8, j + 9], "close"] = 11.0
        b.loc[[j + 1, j + 8, j + 9], "high"] = 11.0
        q = events(b).tickets
        self.assertEqual(
            list(q[:, 0]), [minute("2024-03-11 14:00"), minute("2024-03-11 15:45")]
        )
        self.assertEqual(list(q[:, 2]), [8, 8])
        np.testing.assert_array_equal(q, schedule(b, WARM).tickets)
        np.testing.assert_array_equal(q[:1], events(b.iloc[: j + 3]).tickets)
        b.loc[j, "high"] = np.nan
        self.assertFalse(len(events(b).tickets))

    def test_weekend(self):
        b = self.frame()
        j = (minute("2024-06-08 13:45") + W) // 15
        b.loc[j, "close"] = 11
        self.assertEqual(
            events(b, weekends=True).tickets[0, 0], minute("2024-06-08 14:00")
        )
        self.assertEqual(len(events(b).tickets), 0)
        self.assertEqual(len(events(b, hours=1).tickets), 0)

    def test_fees_and_scale(self):
        self.assertEqual(periods()["y2026"], (728, 1062))
        self.assertEqual(scenarios("USDC", "y2026")["standard"].fee, 4)
        self.assertEqual(scenarios("USDC", "whole")["standard"].fee, 5)
        self.assertEqual(scenarios("Bybit", "whole")["standard"].fee, 5.5)
        self.assertEqual(0.001 * price_scale("ETH", "Bybit") * 3020, 0.01 * 3020)
        self.assertEqual(price_scale("BTC", "Bybit"), 1)
        self.assertEqual(price_scale("ETH", "USDC"), 1)

    def test_missing_settlement(self):
        j = epoch_ms(FIRST) + np.arange(3) * 28800000
        a = np.full((1440, 4), 33.0)
        p = np.array([np.nan, 34, 32])
        data = settlements(j, np.zeros(3), p, a)
        np.testing.assert_array_equal(data.px, [33, 34, 32])
        with self.assertRaises(AssertionError):
            settlements(j[:-1], np.zeros(2), p[:-1], a)

    def test_notional_and_rpi(self):
        d = epoch_ms(FIRST) // 1000
        src = io.StringIO()
        src.write(
            "timestamp,symbol,side,size,price,tickDirection,trdMatchID,grossValue,homeNotional,foreignNotional,RPI\n"
        )
        for i, (t, p, rpi) in enumerate(
            [(0.08, 101, 0), (0.06, 99, 0), (0.12, 102, 1), (0.16, 100, 0)]
        ):
            src.write(f"{d + t},ETHUSDT,Buy,1,{p},PlusTick,id{i},0,1,{p},{rpi}\n")
        out = subprocess.run(
            [compile_tool("byscan"), str(d), "ETHUSDT"],
            input=src.getvalue().encode(),
            capture_output=True,
            check=True,
        )
        a = np.frombuffer(out.stdout, "<i4", count=5)
        m = np.frombuffer(out.stdout, "<f8", offset=86400 * 20, count=8)
        np.testing.assert_array_equal(a, [990000, 1010000, 990000, 1000000, 300])
        np.testing.assert_array_equal(m, [99, 102, 99, 100, 4, 402, 4, 102])
        self.assertEqual(out.stderr.strip(), b"4 1 0 0 1 0 0 1")

    def test_venue_boundary(self):
        d = epoch_ms(FIRST)
        y = dict(
            retCode=0,
            result=dict(
                category="linear",
                symbol="ETHUSDT",
                list=[
                    [str(d + 60000), "2", "3", "1", "2"],
                    [str(d), "2", "3", "1", "2"],
                ],
            ),
        )
        v = constituents(y, "ETH", "mark1", d, d + 120000)
        self.assertEqual(v[0, 0], d)
        with self.assertRaises(AssertionError):
            constituents(y, "ETH", "mark1", d, d + 60000)

    def test_relative_return(self):
        a = np.array([[1010, 900], [980, 990], [1020, 970]])
        x = logret(a)
        self.assertAlmostEqual(np.exp((x[:, 0] - x[:, 1]).sum()), 1020 / 970)


if __name__ == "__main__":
    unittest.main()
