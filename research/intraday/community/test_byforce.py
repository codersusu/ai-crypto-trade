"""Bybit side semantics, receipt order and day-paired inference."""

import unittest
import pandas as pd
import numpy as np
from byforce import paired, normalized, A, B
from byforce_feed import decode
from snapshots import U, times, select, trade


class TestAllLiquidation(unittest.TestCase):
    def test_one_notification_many_fills(self):
        row = {
            "s": "ETHUSDT",
            "v": "12.134",
            "p": "1001.1",
            "S": "Buy",
            "T": A + 90_000,
        }
        z = list(
            decode(
                dict(
                    type="snapshot",
                    topic="allLiquidation.ETHUSDT",
                    ts=A + 90_123,
                    data=[row, {**row, "S": "Sell"}],
                ),
                A + 90_346,
                3,
            )
        )
        self.assertEqual(len(z), 2)
        self.assertEqual([x[4] for x in z], ["sell", "buy"])
        self.assertEqual([x[-1] for x in z], [0, 1])
        self.assertEqual(z[0][:4], [A + 90_346, A + 90_123, A + 90_000, "ETHUSDT"])

    def test_strict_end_and_previous_probe(self):
        clock = pd.DataFrame(
            dict(recv=[A - 20, B], offset=[10.0, 99.0], uncertainty=[2.0, 2.0])
        )
        df = pd.DataFrame(
            {
                "recv": [A - 11, A - 10, B - 11, B - 10],
                "update": [A - 15, A - 13, B - 15, B - 13],
            }
        )
        with self.assertRaisesRegex(AssertionError, "clock missing"):
            normalized(df, clock.tail(1), A, B)
        r = normalized(df, clock, A, B)
        self.assertEqual(r.local_timestamp.tolist(), [A * 1000, B * 1000 - 1000])

    def test_no_execution_at_bankruptcy_price(self):
        t = np.array([A + 90_000, A + 90_003])
        df = pd.DataFrame(
            dict(
                timestamp=t * 1000,
                local_timestamp=t * 1000 + 100_001,
                price=[1100.0, 1010.0],
                amount=[10.0, 10.0],
                side=["sell", "buy"],
            )
        )
        y, c = select(df, A * 1000, B * 1000, 250, 0.001, 20)
        self.assertEqual(c["signals"], 1)
        self.assertEqual(y.side.tolist(), [1])
        self.assertEqual(times(y, 500).item(), A // 1000 + 91)

        def book(pos):
            b = np.array([[pos[0] * U, pos[0] * U, 991.0, 2.0, 992.0, 2.0]])
            return b, np.array([True])

        _, z = trade(y, book, 500, y.side.to_numpy(), 0.5)
        self.assertEqual(z["px"][0], 992.0)
        self.assertLess(z["net"][0], -10)

    def test_draw_identical_calendar_days(self):
        x = pd.DataFrame(
            dict(
                asset="BTC",
                depth=0.5,
                rule="reverse",
                delay="500",
                day=[1, 2, 1, 2],
                provider=["Bybit", "Bybit", "Binance", "Binance"],
                paired=[1, 2, 1, 2],
                sum_net=[-100.0, 100.0, -105.0, 90.0],
            )
        )
        v = paired(x, True).iloc[0]
        self.assertAlmostEqual(v.difference, 5)
        self.assertAlmostEqual(v.lower, 5)
        self.assertAlmostEqual(v.upper, 5)
        x.loc[x.provider.eq("Bybit"), ["paired", "sum_net"]] = 0
        z = paired(x, True).iloc[0]
        self.assertEqual(z.reps, 0)
        self.assertTrue(np.isnan(z.difference))


if __name__ == "__main__":
    unittest.main()
