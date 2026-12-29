"""Synthetic orders only. No account queries or network required."""

from __future__ import annotations

import unittest
import numpy as np
import pandas as pd

from fill_math import aggregate, DAY, SCALE, stitch, votes, segmented_sum, charge_view
from fill_cohorts import month_table, advance, status, transfer

M = 60000


def sample(stamp, q, price, initial=0, who=None):
    if who is None:
        who = np.zeros(len(q), int)
    keys, index = np.unique(who, return_inverse=True)
    label = np.array([b"a", b"b", b"c", b"d", b"e", b"f"])[keys]
    delta = np.array(q) * SCALE
    starts = np.flatnonzero(np.r_[True, np.diff(index) != 0])
    before = segmented_sum(delta, starts) - delta + initial * SCALE
    a = (
        np.array(price, float)
        if np.ndim(price)
        else np.full(len(q), price, dtype=float)
    )
    f = np.abs(a * delta / SCALE) * 0.0004
    return dict(
        keys=label,
        owner=index,
        time=np.array(stamp, "i8"),
        prev=before,
        qty=delta,
        price=a,
        reported=np.zeros_like(a),
        fee=f,
        builder=np.zeros_like(a),
        liquidated=np.zeros(len(q), bool),
        crossed=np.ones(len(q), bool),
    )


def rates():
    return pd.DataFrame(
        dict(
            ms=[60 * M, 120 * M, DAY, DAY + 60 * M],
            rate=[0.01, 0.02, -0.01, -0.02],
            oracle=[100.0] * 4,
        )
    )


def compute(x):
    return aggregate(x, rates())


def month(x, mark1=100.0, mark2=105.0):
    y = [compute(a) for a in x]
    return month_table(
        [a[0] for a in y],
        [a[1] for a in y],
        rates(),
        mark1,
        mark2,
        pd.Series([999.0], index=[b"a"]),
    )


class FillTests(unittest.TestCase):
    def test_partial_and_flip(self):
        x = sample(
            [2 * M, 3 * M, 19 * M, 20 * M, 31 * M, 71 * M, 120 * M],
            [1, 1, -1, -1, -2, 3, -1],
            100.0,
        )
        z, _, w = compute(x)
        self.assertEqual(w["flips"], 1)
        self.assertEqual(w["broken"], 0)
        self.assertEqual(z.q_n.iloc[0], 1)
        self.assertAlmostEqual(z.q_volume.iloc[0], 400)
        self.assertGreater(z.paid.iloc[0], 0)
        self.assertEqual(z.q_under.iloc[0], 0)

    def test_funding_and_cash(self):
        x = sample([10 * M, 60 * M, 121 * M], [4, -1, -3], [100, 103, 109])
        d = month([x]).iloc[0]
        self.assertAlmostEqual(d.gross, 30)
        self.assertAlmostEqual(d.funding, -10)
        self.assertAlmostEqual(d.opposite, 1)
        self.assertAlmostEqual(d.net, 30 - 10 - 830 * 0.0004)
        self.assertAlmostEqual(d.net, d.q_net)
        self.assertTrue(d.small)
        self.assertTrue(d.continuous)
        self.assertFalse(d.reconciled)
        self.assertTrue(d.complete)

    def test_marked_inventory(self):
        a = sample([30 * M, 80 * M], [1, -1], [98, 104], initial=2)
        d = month([a]).iloc[0]
        self.assertFalse(d.flat)
        self.assertAlmostEqual(d.gross, 6 + 2 * 5)
        self.assertAlmostEqual(d.funding, -3 - 4 + 2 + 4)
        self.assertFalse(d.primary)

    def test_midnight_match(self):
        a = sample([DAY - 15 * M], [1], 100)
        b = sample([DAY + 5 * M], [-1], 103, initial=1)
        cross = stitch(compute(a)[1], compute(b)[1])
        self.assertEqual(cross.q_n.sum(), 1)
        d = month([a, b]).iloc[0]
        self.assertEqual(d.q_n, 1)
        self.assertEqual(d.joined, 1)
        self.assertAlmostEqual(d.q_funding, 1)
        self.assertAlmostEqual(d.net, 3 + 1 - 203 * 0.0004)
        self.assertAlmostEqual(d.net, d.q_net)

    def test_broken_position(self):
        a = sample([DAY - 15 * M], [1], 100)
        b = sample([DAY + 5 * M], [-3], 103, initial=3)
        d = month([a, b]).iloc[0]
        self.assertFalse(d.continuous)
        self.assertEqual(d.joined, 0)
        self.assertEqual(d.q_n, 0)

    def test_censoring_and_funding_times(self):
        q = np.array([1, -1, -1, 1]) * SCALE
        times = np.array([0, 60 * M, 90 * M, DAY])
        inc, rev = charge_view(times, q, rates())
        self.assertAlmostEqual(inc.sum(), -1 + 2 - 1)
        self.assertAlmostEqual(rev.sum(), 2)
        z = month([sample([60 * M, 365 * M], [1, -1], 100)]).iloc[0]
        self.assertEqual(z.q_over, 1)
        self.assertEqual(z.q_n, 0)

    def test_first_signal_per_minute_and_no_position_lookahead(self):
        d = pd.Timestamp("1970-01-01").date()
        x = sample(
            [1000, 2000, 3000, 70_000, 80_000, 10_000],
            [1, -1, -1, 1, 1, -1],
            100,
            who=[0] * 5 + [1],
        )
        plan = pd.DataFrame(
            dict(
                key=[b"b", b"a"],
                top=[False, True],
                bottom=[True, False],
                balance=[0, 0],
            )
        )
        v = votes(x, plan, d)
        self.assertEqual(v[2, 0].tolist(), [1, 1])
        self.assertEqual(v[2, 1].tolist(), [1, 0])
        x["prev"][:] = 200
        x["reported"][:] = 1000
        np.testing.assert_array_equal(votes(x, plan, d), v)
        advance(plan, pd.DataFrame(dict(key=[b"a", b"b"], change=[SCALE, -SCALE])))
        self.assertEqual(plan.balance.tolist(), [-SCALE, SCALE])

    def test_inactive_next_month(self):
        a = [
            sample(i * DAY + np.array([M, 21 * M, 30 * M, 53 * M]), [1, -1, 1, -1], 100)
            for i in range(5)
        ]
        r = month(a)
        self.assertEqual(int(r.primary.sum()), 1)
        self.assertEqual(len(status(r)), 1)
        obs = transfer(r, r.iloc[:0]).iloc[0]
        self.assertFalse(obs.active)
        self.assertEqual(obs.next_net, 0.0)
        self.assertTrue(obs.match)


if __name__ == "__main__":
    unittest.main()
