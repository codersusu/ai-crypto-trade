from __future__ import annotations

import unittest
import pandas as pd
import numpy as np
from fill_persistence import holm, conditional, evidence, prepare


class TestPersistence(unittest.TestCase):
    def test_strata(self):
        z = conditional([(4, 2, 2, 2), (4, 2, 2, 2), (10, 10, 7, 7)])
        self.assertAlmostEqual(z["p_repeat"], 1 / 36)
        self.assertEqual(z["observed"], 11)
        self.assertAlmostEqual(z["expected"], 9)
        self.assertEqual(z["nonconstant"], 2)
        self.assertEqual(z["mixed"], 8)
        self.assertAlmostEqual(z["within_gap"], 1.0)
        self.assertEqual(conditional([(4, 2, 1, 0)])["p_repeat"], 1.0)
        self.assertAlmostEqual(conditional([(5, 4, 3, 3)])["p_repeat"], 0.4)
        self.assertEqual(conditional([])["p_repeat"], 1.0)

    def test_holm(self):
        np.testing.assert_allclose(
            holm([0.004, 0.003, 0.6, 0.01]), [0.012, 0.012, 0.6, 0.02]
        )
        np.testing.assert_allclose(holm([0.9, 0.7]), [1, 1])

    def test_first_and_activity(self):
        raw = pd.DataFrame(
            dict(
                period=[1, 1, 1, 2, 2, 3],
                key=[2, 4, 9, 2, 8, 4],
                volume=4.0,
                maker_volume=1.0,
                net=[5, 4, -1, 50, -1, 5],
                next_net=[1, 0, 3, -50, 0, 6],
                active=[True, False, True, True, False, True],
                match=True,
            )
        )
        first = prepare(raw)
        self.assertEqual(first.key.to_list(), [2, 4, 9, 8])
        x = evidence(first, "registered")
        self.assertEqual(x["assessed"], 4)
        self.assertEqual(x["prior_positive"], 2)
        self.assertEqual(x["repeat_positive"], 1)
        self.assertAlmostEqual(x["winners_share"], 0.5)
        self.assertAlmostEqual(x["others_share"], 0.5)
        self.assertAlmostEqual(evidence(first, "remained")["winners_share"], 1.0)
