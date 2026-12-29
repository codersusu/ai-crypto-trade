"""Tiny fully independent draws, including common-calendar nulls."""

import unittest
import numpy as np
from uncertainty import SEED, weights, inference, logret


class Tests(unittest.TestCase):
    def test_calendar(self):
        n, k, samples = 31, 7, 199
        actual = weights(n, k, reps=samples)
        rng = np.random.default_rng(SEED)
        value = np.arange(n, dtype=float) ** 2
        expected = []
        for _ in range(samples):
            x = []
            while len(x) < n:
                start = int(rng.integers(0, n))
                x.extend(value[(i + start) % n] for i in range(k))
            expected.append(np.mean(x[:n]))
        np.testing.assert_allclose(actual @ value, expected)

    def test_flat_and_multiple(self):
        rng = np.random.default_rng(42)
        z = rng.normal(0.0005, 0.01, (92, 20))
        z[:, 1] = z[:, 0]
        z[:, 2] = 0.0
        w = weights(len(z), 13, 500)
        table = inference(z, 365, 13, w)
        self.assertEqual(table.testable.iloc[0], 19)
        self.assertTrue(np.isnan(table.p_joint.iloc[2]))
        self.assertEqual(table.estimate.iloc[2], 0.0)
        np.testing.assert_allclose(table.iloc[0], table.iloc[1])
        self.assertFalse((table.p_joint < table.p_individual).any())
        pair = inference(z[:, :2], 365, 13, w)
        self.assertGreaterEqual(table.critical95.iloc[0], pair.critical95.iloc[0])
        self.assertLessEqual(
            table.simultaneous_lower.iloc[0], pair.simultaneous_lower.iloc[0]
        )
        np.testing.assert_allclose(table.estimate, np.expm1(z.mean(0) * 365))

    def test_endpoint(self):
        a = np.array([[1000, 1010], [1001, 990], [1020, 970.0]])
        np.testing.assert_allclose(np.exp(logret(a).sum(0)), a[-1] / 1000.0)


if __name__ == "__main__":
    unittest.main()
