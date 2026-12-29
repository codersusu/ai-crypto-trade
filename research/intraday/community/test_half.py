"""Closed, surviving, untraded, and broken public month transitions."""

import unittest
import pandas as pd
import numpy as np
from fill_half import one, facts, FIELDS, SCALE


class TestFollow(unittest.TestCase):
    def sample(self):
        bal = pd.Series(
            np.array([2, 0, 4, 0, -1]) * SCALE,
            index=pd.Index(list("abcde"), name="key"),
        )
        df = pd.DataFrame(
            dict(
                key=["a", "c", "d"],
                events=[1, 1, 1],
                complete=True,
                before=[2 * SCALE, 0, 0],
                after=[0, SCALE, 0],
                primary=False,
                funding=[-0.5, 0.0, 0.0],
                net=[1.5, 0.0, -2.0],
                **dict.fromkeys(FIELDS, 0.0),
            )
        )
        df["paid"] = [1.0, 0.0, 1.0]
        df["cash"] = [23.0, 3.0, -1.0]
        df["volume"] = [23.0, 3.0, 2.0]
        return one(df, bal, 10, 12, 1.0)

    def test_idle_without_reset(self):
        x, end = self.sample()
        self.assertAlmostEqual(x.net.loc["e"], -1)
        self.assertEqual(x.loc["e", "carry_idle"], 1)
        self.assertEqual(end.loc["e"], -SCALE)
        self.assertEqual(x.loc["b", "net"], 0)
        self.assertFalse(x.loc["c", "match"])
        self.assertTrue(x.loc["d", "match"])

    def test_denominator(self):
        x, _ = self.sample()
        x = x.assign(two_halves=False, end=0, positive_months=0)
        r = facts(x)
        self.assertEqual((r["initial"], r["verified"], r["unknown"]), (5, 4, 1))
        self.assertEqual((r["sign_low"], r["sign_high"]), (0.2, 0.4))
