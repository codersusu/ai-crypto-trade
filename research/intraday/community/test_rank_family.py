"""Training-period boundaries and synchronous draws are selection controls."""

import unittest

import numpy as np
from rank_family import ORIGINAL, VARIANT, variant
from rank_family_bands import simultaneous
from uncertainty import inference, weights, logret


class JointTests(unittest.TestCase):
    def test_batch_invariance_against_reference(self):
        random = np.random.default_rng(42)
        delta = random.normal(0.0001, 0.004, size=(211, 17))
        delta[:, 0] = 0
        delta[:, 5] = delta[:, 3]
        delta[:, -1] = -delta[:, 4]
        draws = weights(211, 30, 500)
        test = inference(delta, 365, 30, draws)
        expected = inference(-delta, 365, 30, draws)
        for batch in (1, 5, 20):
            got, metrics = simultaneous(delta, draws, batch=batch)
            for name in (
                "estimate",
                "log_sd",
                "lower",
                "upper",
                "simultaneous_lower",
                "p_individual",
                "p_joint",
            ):
                np.testing.assert_allclose(
                    got[name], test[name], rtol=1e-10, atol=1e-10, equal_nan=True
                )
            np.testing.assert_allclose(
                got.simultaneous_upper,
                1 / (1 + expected.simultaneous_lower) - 1,
                rtol=1e-10,
                equal_nan=True,
            )
            self.assertEqual(metrics["testable"], 16)

    def test_wealth_cut_carries_previous_day(self):
        nav = np.array(
            [[1010, 900], [1040, 850], [1200, 1040], [1150, 995]], dtype=float
        )
        d = logret(nav)
        np.testing.assert_allclose(np.exp(d[2:].sum(axis=0)), nav[-1] / nav[1])

    def test_size_change_is_unique(self):
        text = "a\n" + ORIGINAL + "\nb"
        self.assertEqual(variant(text), "a\n" + VARIANT + "\nb")
        for bad in ("unchanged", text + text):
            with self.assertRaises(AssertionError):
                variant(bad)


if __name__ == "__main__":
    unittest.main()
