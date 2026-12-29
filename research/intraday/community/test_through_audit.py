from unittest import TestCase
from types import SimpleNamespace
import numpy as np
import pandas as pd
from through_audit import impact, detail


class Audit(TestCase):
    def test_flag_and_preceding(self):
        bad = np.zeros(2880, dtype=bool)
        bad[[60, 65, 112, 150, 151, 154, 158]] = True
        t = np.array([60, 65, 85, 110, 150, 151, 155, 1500])
        b = SimpleNamespace(tickets=t[:, None])
        status = np.array([-2, -1, -5, 2, -3, 3, 7, 10])
        r = pd.DataFrame(
            dict(
                minute=[110, 151, 155, 1500],
                entry=[6602, 9063, 9307, 90010],
                exit=[6832, 9139, 9500, 90031],
                before=[1000, 1004, 1001, 1003],
                after=[1004, 1001, 1003, 1014],
            )
        )
        f = pd.DataFrame(
            dict(
                second=[6602, 6832, 9063, 9139, 9307, 9500, 90010, 90031],
                why=[0, 1] * 4,
            )
        )
        a = impact(b, status, r, f, bad)
        self.assertEqual(a["trades"], 4)
        self.assertEqual(a["sent_bad"], 4)
        self.assertEqual(a["accepted_bad"], 3)
        self.assertEqual(a["entry_bad"], 1)
        self.assertEqual(a["prior15_bad"], 2)
        self.assertEqual(a["exit_bad"], 1)
        self.assertEqual(a["overlap_bad"], 3)
        self.assertEqual(a["discount_minute"], 8)
        self.assertEqual(a["discount_day"], 8)

    def test_detection(self):
        k = np.ones((5, 9))
        x = k.copy()
        k[0, :] = np.nan
        x[1, 3] = 2.0
        x[2, 5] += 1.0e-5
        x[3, 4] = 0
        x[4, 6] = 5.0
        z = detail(k, x, "2025-01-01")
        self.assertEqual(z.index.tolist(), [0, 1, 3, 4])
        self.assertEqual(z.missing.sum(), 1)
        self.assertEqual(z.price.sum(), 1)
        self.assertEqual(z.mismatch.sum(), 2)
        self.assertEqual(z.trades.sum(), 1)
