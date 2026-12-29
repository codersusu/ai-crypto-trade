from __future__ import annotations

import unittest
import pandas as pd
from role_cost import classify, select, repriced, summary, sections


class RoleTest(unittest.TestCase):
    def setUp(self):
        self.x = pd.DataFrame(
            {
                "key": range(100),
                "paid": [-0.1, 0.5] * 50,
                "builder": [0.0, 0.20] * 50,
                "gross": [-0.05, 0.45] * 50,
                "funding": 0.0,
                "volume": 1000.0,
                "maker_volume": [800.0, 200.0, 300.0, 1000.0] * 25,
                "liquidated": 0,
                "complete": True,
                "flat": True,
                "events": 20,
                "active_days": 5,
                "small": False,
                "primary": True,
            }
        )
        self.x["net"] = self.x.gross - self.x.paid
        self.x["role"] = classify(self.x)

    def test_select(self):
        self.assertEqual(
            self.x.role.tolist()[:4],
            ["mostly_maker", "mostly_taker", "mixed", "mostly_maker"],
        )
        self.x.loc[1, "active_days"] = 4
        self.x.loc[2, "events"] = 19
        self.x.loc[3, "flat"] = False
        self.assertEqual(len(select(self.x, "broad")), 97)
        self.assertEqual(len(select(self.x, "intraday")), 100)
        self.x.loc[:10, "small"] = True
        self.assertEqual(len(list(sections(self.x))), 4)

    def test_budget(self):
        z = repriced(self.x)
        self.assertEqual((z["fees_lost"], z["fees_saved"]), (50, 50))
        self.assertEqual(z["positive_0"], 50)
        self.assertEqual(z["positive_4"], 50)
        self.assertEqual(z["positive_4_5"], 0)
        self.assertEqual(z["two_five_positive"], 50)
        self.assertEqual(z["ex_builder_positive"], 100)
        self.assertIsNone(summary(self.x.iloc[:19]))
