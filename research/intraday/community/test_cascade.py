from __future__ import annotations

import unittest
import numpy as np
import pandas as pd
from execution import DAY, Case, replay
from ledger import verify
from cascade_events import (
    episodic,
    pressure_signals,
    prior_threshold,
    book,
    alt_triggers,
)
from cascade_alt import match
from cascade_data import START, END, summarise


class CascadeTests(unittest.TestCase):
    def test_calendar_and_cooldown(self):
        time = [1, 61, 65, 123, 126, 180, 187, 248]
        z = [1, 2, 2, 0, -1, 0, 1, -1]
        when, sign = episodic(time, z, 1.0, 60)
        self.assertEqual(list(when), [127, 188, 249])
        self.assertEqual(list(sign), [-1, 1, -1])
        a, b = episodic([], [], 100.0, 60)
        self.assertEqual(len(a) + len(b), 0)

    def test_price_cutoff(self):
        x = np.tile([100.0, 110.0, 90.0, 101.0, 1.0], (4 * 1440, 1))
        x[2880:, 3] = 120.0
        _, old = prior_threshold(x, 2, 4, days=2)
        x[3000:, 3] = 151.0
        _, new = prior_threshold(x, 2, 4, days=2)
        self.assertAlmostEqual(old[0], new[0])
        self.assertNotEqual(old[1], new[1])

    def test_side_and_market_only(self):
        y = pd.DataFrame(
            dict(
                coin=["BTC"] * 3,
                dex="hyperliquid",
                side=["sell", "buy", "buy"],
                price=[100000.0, 100000.0, 100000.0],
                size=[15, 4, 45],
                start_position=[16, -5, -45],
                timestamp=pd.to_datetime(["2025-08-01T04:03:02Z"] * 3),
                liquidation_method=["market", "market", "backstop"],
                trade_id=[10, 11, 12],
                is_liquidation=True,
            )
        )
        events, report, r = summarise(y, "2025-08")
        self.assertEqual(report.row.sum(), 3)
        self.assertEqual(r["inconsistent"], 0)
        self.assertEqual(events.cash.iloc[0], 1100000.0)
        stamp, sign = pressure_signals(events, "BTC")
        self.assertEqual(stamp[0], START * 1440 + 244)
        self.assertEqual(sign[0], 1)

    def test_execution_delays_and_horizons(self):
        b = np.tile(np.array([10_000_000] * 4 + [100_000], dtype="i4"), (DAY, 1))
        y = np.tile(
            np.array([1000, 1e6, 5, -1, 0, 0, 1010, 990, 1000, 0], dtype="f8"),
            (1440, 1),
        )
        ev = np.array([61, 122, 390]), np.array([1, -1, 1])
        for h in (15, 60, 240):
            e = book(ev, True, h, len(y))
            for delay in (2, 10, 120):
                cfg = Case(5, 1, delay)
                d, t, f = replay(e, b, y, cfg, 0, 1)
                verify(d, t, f, cfg, y, b)
                # The second decision can arrive before the first exit is filled.
                busy = h == 240 or (h == 60 and delay == 120)
                self.assertEqual(len(t), 2 if busy else 3, (h, delay))
                self.assertEqual(int(d.overlap.sum()), int(busy))
                self.assertTrue(((t.exit - t.entry) == h * 60).all())

    def test_listing_and_alias(self):
        t = START * 1440 + 120
        x = pd.DataFrame(
            dict(
                coin=["SOL", "SOL", "kBONK", "BTC", "BTC", "SUI"],
                minute=[t, t + 3, t, t, t + 1, t],
                cash=[150000.0, 150000.0, 300000.0, 0.0, 500000.0, -300000.0],
            )
        )
        signals = alt_triggers(x)
        panel = pd.DataFrame(
            dict(
                symbol=["SOL", "SUI", "SUI", "kBONK"],
                day=START,
                rank=[1, 2, 3, 4],
                id=np.arange(4),
            )
        )
        ranks = np.tile(np.arange(4), (END, 1))
        p, table = match(signals, panel, ranks)
        self.assertEqual(table.matched.sum(), 1)
        self.assertEqual(p[START * 96 + 9, 0], 1)
        self.assertEqual(np.count_nonzero(p), 1)
