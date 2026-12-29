"""Synthetic annual growth and synchronized bootstrap checks."""

import unittest
import numpy as np
from targets import compound, needed, upper
from uncertainty import weights


class TestDistance(unittest.TestCase):
    def test_constant_volume(self):
        a = np.ones((20, 2))
        v = np.tile([1.0, 2.0], (20, 1))
        np.testing.assert_allclose(needed(a, v, 0), 0, atol=1e-9)
        for k in [0.5, 1.0]:
            ans = needed(a, v, k)
            np.testing.assert_allclose(ans, 10000 * ((1 + k) ** (1 / 365) - 1) / v[0])

    def test_dormant_day_kept(self):
        a = np.array([[1.1], [0.99], [1.01]])
        v = np.array([[0.0], [1.0], [0.0]])
        x = needed(a, v, 0)
        self.assertAlmostEqual(x[0], 10000 * (1 / (1.1 * 1.01) - 0.99))
        self.assertLess(x[0], 0)
        self.assertAlmostEqual(compound(a, v, x)[0], 0)

    def test_single_upper_direction(self):
        z = np.random.default_rng(42).normal(0.0001, 0.004, size=(100, 1))
        w = weights(100, 10, 250)
        q, _, stats = upper(z, 10, w)
        s = w @ z * 365
        m = z.mean() * 365
        crit = np.quantile((m - s) / s.std(ddof=1), 0.95)
        self.assertAlmostEqual(q[0], np.expm1(m + crit * s.std(ddof=1)))
        self.assertAlmostEqual(stats.critical95.iloc[0], crit)

    def test_duplicate_paths_do_not_inflate_bound(self):
        z = np.random.default_rng(43).normal(0.0002, 0.005, size=(154, 1))
        w = weights(154, 30, 300)
        q, _, _ = upper(z, 30, w)
        a, _, _ = upper(np.repeat(z, 5, axis=1), 30, w)
        np.testing.assert_allclose(a, q[0], atol=1e-10)


if __name__ == "__main__":
    unittest.main()
