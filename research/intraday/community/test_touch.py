from datetime import date
import unittest

import numpy as np
from execution import DAY, Case, replay
from quotes import DELAYS, epoch_ms
from recipes import Signals
from touch_model import CONFIG, pack, touch


class TestTopOfBook(unittest.TestCase):
    def setUp(self):
        self.b = np.tile(np.array([10_000_000] * 4 + [100_000], dtype="i4"), (DAY, 1))
        self.q = np.tile(
            np.array([9_999_900, 10_000_100, 5_000, 5_000, 2], dtype="i4"), (DAY, 1)
        )
        self.y = np.tile(
            np.array([1000, 1e6, 5, -1, 0, 0, 1010, 990, 1000, 0], dtype="f8"),
            (1440, 1),
        )
        empty = np.empty(0, dtype="i4")
        self.long = Signals(np.array([[120.0, 1, 0, 0, 0, 0, 0]]), empty, empty)
        self.open = 120 * 60 + 2
        self.end = self.open + 14400

    def go(self, policy="touch"):
        return touch(self.long, self.b, self.y, self.q, CONFIG[policy])

    def test_equal_with_matching_bid_ask(self):
        # Synthetic zero spread. Production pack rejects locked markets.
        self.q[:, :2] = 10_000_000
        for base, new in zip(
            replay(self.long, self.b, self.y, Case(cost=0), 0, 1),
            self.go()[:3],
            strict=True,
        ):
            np.testing.assert_array_equal(base, new)

    def test_quote_without_trade(self):
        self.b[self.open] = 0
        d, r, f, c = self.go()
        self.assertEqual(len(r), 1)
        self.assertAlmostEqual(r.entry_px[0], 1000.01)
        self.assertAlmostEqual(r.exit_px[0], 999.99)
        self.assertAlmostEqual(d.nav[0], 1000 - 0.005 - 0.25)
        self.assertEqual(
            len(replay(self.long, self.b, self.y, Case(cost=0), 0, 1)[1]), 0
        )

    def test_short(self):
        self.long.tickets[0, 1] = -1
        self.q[self.open, 2] = 91
        _, r, _, _ = self.go()
        self.assertEqual(r.lots[0], 45)
        self.assertAlmostEqual(r.entry_px[0], 999.99)
        self.assertAlmostEqual(r.exit_px[0], 1000.01)

    def test_ages(self):
        for age, base, fresh, tie in [
            (-1, 0, 0, 0),
            (0, 1, 1, 0),
            (1, 1, 1, 1),
            (1001, 1, 0, 1),
            (5000, 1, 0, 1),
            (5001, 0, 0, 0),
        ]:
            self.q[self.open, 4] = age
            self.assertEqual(len(self.go()[1]), base)
            self.assertEqual(len(self.go("fresh")[1]), fresh)
            self.assertEqual(len(self.go("exclude_ties")[1]), tie)

    def test_insufficient_and_partial(self):
        self.q[self.open, 3] = 1
        d, r, *_ = self.go()
        self.assertEqual(d.no_capacity[0], 1)
        self.assertEqual(len(r), 0)
        self.q[self.open, 3] = 181
        d, r, *_ = self.go()
        self.assertEqual(d.partial[0], 1)
        self.assertEqual(r.lots[0], 90)
        self.assertEqual(self.go("full")[1].lots[0], 181)

    def test_no_double_count(self):
        self.q[self.end : self.end + 5, 2] = 200
        self.q[self.end + 3 : self.end + 5, 2] = 300
        self.q[self.end + 5, 0] -= 100
        self.q[self.end + 5, 2] = 200
        d, r, f, c = self.go()
        np.testing.assert_array_equal(f.lots, [250, -100, -50, -100])
        np.testing.assert_array_equal(
            f.second, [self.open, self.end, self.end + 3, self.end + 5]
        )
        self.assertEqual(r.exit_wait[0], 5)

    def test_outage_and_settlement(self):
        self.q[self.end : self.end + 120, 4] = -1
        self.y[self.end // 60 + 1, 3:6] = [self.end + 58, 0.001, 1000]
        d, r, f, c = self.go()
        self.assertEqual(r.exit_wait[0], 120)
        self.assertEqual(c["settlements"], 1)
        self.assertAlmostEqual(d.paid[0], 0.25)
        self.assertAlmostEqual(d.nav[0], 1000 - 0.005 - 0.25 - 0.25)

    def test_late_barrier_keeps_signal_clock(self):
        self.long.tickets[0, 2] = 999.0
        self.q[self.open + 30, 0] = 9_980_000
        self.b[self.open + 33, 2] = 9_980_000
        _, r, *_ = self.go()
        self.assertEqual(r.reason[0], 3)
        self.assertEqual(r.exit[0], self.open + 36)

    def test_packing_no_lookahead(self):
        d = date(2023, 6, 9)
        a = np.tile(
            np.array([0.0, 0.0, 999.99, 1.121, 1000.01, 0.324]), (1440, len(DELAYS), 1)
        )
        a[:, :, 0] = (
            epoch_ms(d) * 1000 + np.arange(1440)[:, None] * 60000000 + DELAYS * 1000
        )
        a[0, 2, 2] = 999.0
        a[0, 3, 2] = 998.0
        a[0, 3, 0] -= 1001
        a[0, 4, 0] -= 5_000_001
        q = pack(a, d)
        np.testing.assert_array_equal(q[0], [9999900, 10000100, 1121, 324, 0])
        np.testing.assert_array_equal(q[1], [9980000, 10000100, 1121, 324, 2])
        self.assertEqual(q[2, 4], -1)
        a[0, 4, 0] += 5_000_002
        with self.assertRaises(AssertionError):
            pack(a, d)
