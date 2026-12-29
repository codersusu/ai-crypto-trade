"""Clock, queue, timestamp and cross-market invariants on synthetic inputs."""

from datetime import date
import unittest
import numpy as np
import pandas as pd

from comparison import decode, walk, minimum, blocks
from pulse import FIELDS
from quotes import DELAYS, epoch_ms
from venue_data import DAY, EPOCH, state_inputs, schedule, bf_x, W
from public_data import WARM
from recipes import new_york
from bfarchive import reduce_trades
from queue_data import snapshots, AT2
from maker import model, stats
from venues import sums
from live_rebuild import rebuild, classify


class Books(unittest.TestCase):
    def one(self):
        values = [
            x for sign in (-1, 1) for i in range(1, 6) for x in (1000 + sign * i, 0.05)
        ]
        t = EPOCH + 2000
        frame = pd.DataFrame(
            [
                [t, "ETHUSDC", t - 700, t - 740, 2, *values],
                [t + 2000, "ETHUSDC", t - 700, t - 740, 2, *values],
            ],
            columns=FIELDS,
        )
        return frame, np.arange(t, t + 6000, 2000)

    def test_partial_walk_side(self):
        f, g = self.one()
        q = decode(f, g, "ETHUSDC", "local", 150)
        buy = walk(q, 1, 1, 5)
        sell = walk(q, -1, 1, 5)
        np.testing.assert_array_equal(buy["match"], [True, True, False])
        self.assertAlmostEqual(buy["price"][0], 1002)
        self.assertAlmostEqual(sell["price"][0], 998)
        self.assertAlmostEqual(buy["cost"][0], 20 + 1.002 * 4)
        self.assertAlmostEqual(sell["cost"][0], 20 + 0.998 * 4)
        self.assertFalse(walk(q, -1, 0.5, 5)["match"].any())
        np.testing.assert_array_equal(walk(q, 1, 1, 1)["match"], [True, False, False])

    def test_minimum_and_crossed(self):
        f, g = self.one()
        f.loc[0, "ask1p"] = 999.0
        q = decode(f, g, "ETHUSDC", "field", 19.8)
        self.assertFalse(q["valid"][0])
        self.assertFalse(walk(q, 1, 1, 5)["match"].any())
        np.testing.assert_array_equal(
            minimum("BTCUSDC", np.array([EPOCH, epoch_ms(date(2026, 5, 1))])),
            [100.0, 50.0],
        )

    def test_resample_unit(self):
        m, counts, v = blocks(np.array([1.0, np.nan, 1.0, 1.0]), np.array([0, 0, 1, 1]))
        self.assertEqual(m["observed_blocks"], 2)
        self.assertEqual(m["diff_low"], 1.0)
        np.testing.assert_array_equal(counts, v)

    def test_fee_venue_direction(self):
        gross, both, net = sums(
            (np.array([100.0, 100.0]), np.array([99.0, 99.0])),
            5.0,
            np.array([1.0, -1.0]),
            np.array([0.5, 0.5]),
        )
        np.testing.assert_allclose(gross, [-100.0, 100.0])
        np.testing.assert_allclose(both, [-150.0, 150.0])
        np.testing.assert_allclose(net, [-159.95, 140.05])


class Queues(unittest.TestCase):
    def sample(self):
        d = date(2023, 1, 1)
        a = np.zeros((1440, len(DELAYS), 6))
        a[:, :, 0] = (
            epoch_ms(d) * 1000 + np.arange(1440)[:, None] * 60_000_000 + DELAYS * 1000
        )
        a[:, :, 1] = a[:, :, 0]
        a[:, :, 2:] = [100, 2, 100.1, 3]
        y = a[:, 0].copy()
        a[1, AT2, 2:] = [99.8, 2, 99.9, 3]
        return d, a, y

    def test_at_front_and_reject(self):
        d, a, y = self.sample()
        req, ok, reject, _ = snapshots(d, a, y, 0.01)
        self.assertTrue(ok.all())
        np.testing.assert_array_equal(reject[:4], [0, 0, 1, 0])
        self.assertEqual(req[0, 1], 2.0)
        self.assertEqual(req[1, 1], 3.0)
        self.assertTrue(np.isinf(req[3, 1]))
        y[0, 1] += 901000
        with self.assertRaises(AssertionError):
            snapshots(d, a, y, 0.01)

    def test_partial_and_opportunity(self):
        d, a, y = self.sample()
        z = np.zeros((2880, 4))
        z[0] = [2.5, 0.0, 3000000.0, 0.0]
        z[1] = [0.0, 2.0, 4000000.0, 4000000.0]
        q = model(d, "ETHUSDT", a, y, z, 0.01, 150.0, False)
        mask = np.arange(2880) < 4
        metrics = stats(q, 1.0, mask)
        self.assertEqual(metrics["posted"], 3)
        self.assertEqual(metrics["complete"], 1)
        self.assertEqual(metrics["partial"], 1)
        self.assertEqual(metrics["blank"], 1)
        self.assertEqual(metrics["paired"], 4)
        self.assertEqual(metrics["chased"], 3)
        self.assertEqual(metrics["wait_sum"], 3.0)
        self.assertAlmostEqual(q["weight"][0], 1.0 / 3.0)
        through = model(d, "ETHUSDT", a, y, z, 0.01, 150.0, True)
        self.assertEqual(through["weight"][0], 0.0)
        self.assertEqual(through["weight"][1], 1.0)
        self.assertFalse(q["available"][-1])


class AlternateSources(unittest.TestCase):
    def test_seconds_and_missing(self):
        start = date(2026, 1, 1)
        a = np.array(
            [
                [3, EPOCH, 1.0, 103.0],
                [2, EPOCH, -2.0, 102.0],
                [4, EPOCH + 60001, 0.5, 107.0],
            ]
        )
        s, m, p, stats = reduce_trades(a, start, start + date.resolution)
        self.assertEqual(stats["ties_out_of_order"], 1)
        np.testing.assert_array_equal(s[0], [1020000, 1030000, 1020000, 1030000, 307])
        self.assertEqual(m[0, 7], 1.0)
        self.assertEqual(p.sum(), 3.5)
        warm = np.full((W + 1440, 5), np.nan)
        warm[W - 1] = [100, 101, 99, 100, 10]
        x = bf_x(warm, m)
        self.assertEqual(x[W + 2, 3], 107)
        self.assertEqual(x[W + 2, 4], 0.0)
        self.assertFalse(s[120].any())

    def test_oi_funding_and_clock(self):
        records = []
        for i in range(3):
            for d in (58000, 299999, 8 * 3600000 - 1000):
                origin = EPOCH + i * 8 * 3600000
                records.append(
                    [
                        origin + d,
                        100,
                        99,
                        origin + 8 * 3600000,
                        0.0,
                        i * 0.0001,
                        98.0,
                        d,
                        0.0,
                        0.0,
                    ]
                )
        marks, oi, r, meta = state_inputs(np.array(records, dtype=float), 1)
        self.assertTrue(np.isnan(oi[0]))
        self.assertEqual(oi[1], 299999.0)
        self.assertTrue(np.isnan(oi[2]))
        np.testing.assert_allclose(r.rate, [0.0, 0.0001])
        np.testing.assert_allclose(r.after_rate, [0.0001, 0.0002])
        self.assertEqual(r.sec.iloc[1], DAY * 2 // 3)
        self.assertEqual(meta["max_age_s"], 1.0)
        self.assertTrue(np.isnan(marks[1, 0]))

    def test_shifted_ny_clock(self):
        n = (W // 1440 + 340) * 96
        b = pd.DataFrame(
            {
                "open": np.full(n, 101.0),
                "close": np.full(n, 103.0),
                "high": np.full(n, 102.0),
                "low": np.full(n, 100.0),
                "volume": np.ones(n),
            }
        )
        ref = new_york(b)
        x = schedule(b, WARM)
        self.assertGreater(len(x.tickets), 100)
        np.testing.assert_array_equal(ref.tickets, x.tickets)


class Minutes(unittest.TestCase):
    def test_arrival_cutoff_and_empty_bucket(self):
        x = {
            k: np.asarray(v)
            for k, v in dict(
                minute=[0, 0, 2],
                p=[99.0, 101.0, 105.0],
                q=[2.0, 4.0, 0.5],
                m=[0, 1, 1],
                f=[2, 4, 5],
                l=[3, 4, 9],
            ).items()
        }
        early = rebuild(x, 3, np.array([True, False, True]))
        ref = rebuild(x, 3, np.ones(3, bool))
        self.assertEqual(ref["n"][0], 3)
        self.assertEqual(ref["V"][0], 2.0)
        self.assertEqual(ref["q"][0], 602.0)
        self.assertEqual(ref["Q"][0], 198.0)
        self.assertTrue(np.isnan(ref["c"][1]))
        self.assertEqual(early["c"][0], 99.0)
        final = dict(**ref, f=ref["first"], L=ref["last"])
        use = classify(ref, final, early, np.zeros(3, bool))
        self.assertEqual(use["active"], 2)
        self.assertEqual(use["close_exact"], 1)
        self.assertEqual(use["diff_imbalance"], 1)
        self.assertEqual(use["mixed_exact"], 1)
        use = classify(ref, final, early, np.array([True, False, False]))
        self.assertEqual(use["mixed_exact"], 2)
        self.assertEqual(use["added"], 1)

    def test_no_future_tick(self):
        x = {k: np.array([], dtype=int) for k in ("minute", "p", "q", "m", "f", "l")}
        empty = rebuild(x, 8, np.zeros(0, dtype=bool))
        self.assertTrue(np.isnan(empty["o"]).all())
        self.assertFalse(empty["n"].any())


if __name__ == "__main__":
    unittest.main()
