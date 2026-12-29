"""Two venues may resolve the same order very differently."""

import unittest
import numpy as np
from pair_core import Mode, Panel, account, walk
from pair_replay import check, diagnose, stats


class TestPair(unittest.TestCase):
    def setUp(self):
        n = 3600
        self.t = 1767225600000 + 2000 * np.arange(n)
        self.b = []
        for _ in range(2):
            a = np.ones((n, 2, 5, 2))
            a[:, 0, :, 0] = 999.95 - 0.01 * np.arange(5)
            a[:, 1, :, 0] = 1000.05 + 0.01 * np.arange(5)
            self.b.append(
                dict(a=a, age=np.full(n, 200.0), valid=np.ones(n, dtype=bool))
            )
        self.mode = Mode()

    def move(self, i, sl, change):
        self.b[i]["a"][sl, :, :, 0] += change

    def panel(self):
        for v in self.b:
            v["mid"] = v["a"][:, :, 0, 0].mean(axis=1)
        return Panel("ETH", self.t, self.b)

    def simulate(self):
        p = self.panel()
        h, x = account(p, self.mode, 20)
        check(x, self.mode)
        s = stats(h, x)
        return s, x

    def test_limit(self):
        a = np.array([[101, 0.001], [102, 0.003], [103, 0.1]])
        q, m, p = walk(a, 5, 1, 0.5, 102)
        self.assertEqual(q, 2)
        self.assertAlmostEqual(m, 0.101 * 0.5 + 0.102 * 1.5)
        self.assertEqual(p, 102)
        self.assertEqual(walk(a, 5, 1, 0.5, 100)[0], 0)

    def test_both(self):
        self.move(1, slice(45, 50), 3.0)
        h, x = self.simulate()
        self.assertEqual(h["complete"], 1)
        self.assertEqual(h["sent"], 1)
        self.assertEqual(h["converged"], 1)
        self.assertEqual(x.close_s.iloc[0], 902)
        self.assertAlmostEqual(x.gross.iloc[0], 0.249 * 2.8)
        self.assertAlmostEqual(
            x.pnl.iloc[0], 0.249 * (2.8 - 2000 * 0.0006 - 2003 * 0.0001)
        )
        self.assertLess(h["end_bn"], 500)
        self.assertGreater(h["end_bf"], 500)

    def test_instant_disappears(self):
        self.move(0, 40, 4.0)
        h, x = self.simulate()
        self.assertEqual(h["one_leg"], 1)
        self.assertEqual(h["rounds"], 0)
        self.assertLess(h["net"], 0)
        self.assertEqual(x.repair_s.iloc[0], 2)
        p = self.panel()
        d = diagnose(p, self.mode)[0]
        self.assertEqual(d["triggers"], 1)
        self.assertEqual(d["full"], 1)
        self.assertLess(d["paired_bp"], 0)
        self.assertLess(d["net15_bp"], 0)

    def test_damage(self):
        self.move(1, slice(48, 50), 4.0)
        self.b[0]["a"][49, :, :, 1] = 0.04
        self.move(1, slice(50, 53), 15.0)
        self.b[1]["age"][50:52] = 1800
        h, x = self.simulate()
        self.assertEqual(h["partial_pair"], 1)
        self.assertEqual(x.paired.iloc[0], 100)
        self.assertEqual(x.repair_s.iloc[0], 6)
        self.assertLess(h["net"], 0)

    def test_closing_miss(self):
        self.move(1, slice(40, 42), -4.0)
        self.b[0]["valid"][492:496] = False
        h, x = self.simulate()
        self.assertEqual(h["mixed_closes"], 1)
        self.assertEqual(x.close_gap_s.iloc[0], 8)
        self.assertEqual(x.side.iloc[0], -1)

    def test_carry(self):
        self.move(1, slice(40, None), 4.0)
        h, x = self.simulate()
        self.assertEqual(h["converged"], 0)
        self.assertEqual(h["complete"], 1)
        self.assertEqual(x.close_s.iloc[0], 3602)
        self.assertLess(h["net"], 0)

    def test_ages_and_window(self):
        self.move(0, slice(1, 30), 3.0)
        self.move(1, slice(1650, None), 5.0)
        self.move(0, 120, 4.0)
        self.b[1]["age"][120] = 1001
        h, _ = self.simulate()
        self.assertEqual(h["sent"], 0)
        self.mode = Mode(age=5)
        h, _ = self.simulate()
        self.assertEqual(h["sent"], 1)
