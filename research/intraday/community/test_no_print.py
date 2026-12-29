import unittest
from types import SimpleNamespace
import numpy as np
from no_print import fractions, flags, bounds, SOURCE_DATES


class TestPair(unittest.TestCase):
    def test_six_states(self):
        y = np.tile([1000.0, 1.0e6, 5.0], (6, 1))
        y[0, 1] = 0.0
        y[1, 1] = 999.0
        p = np.arange(6) * 60 + 2
        a = np.zeros((360, 5), "i4")
        a[p, 0] = 10000000
        a[p[2], 0] = 0
        a[p, 4] = [100000, 100000, 0, 10, 15000, 100000]
        state, actual = fractions(a, y, p)
        self.assertEqual(
            list(state),
            ["no_prior", "below_min", "no_tick", "too_thin", "partial", "full"],
        )
        self.assertEqual(actual.sum(), 5)

    def test_same_direction_dedup(self):
        a = {
            r: SimpleNamespace(tickets=np.array([[0, 1], [1, 1], [5, 1]]))
            for r in SOURCE_DATES
        }
        a[next(iter(a))] = SimpleNamespace(tickets=np.array([[1, -1], [2, 1]]))
        np.testing.assert_array_equal(
            flags(a, np.array([2, 62, 122])), [1, 1, 1, 0, 1, 0]
        )

    def test_cluster_resampling(self):
        days = np.array([0, 1, 1])
        w = np.array([[1, 1], [1, 1]])
        self.assertEqual(tuple(bounds(np.array([1.0, 2.0, 3.0]), days, w)), (2.0, 2.0))
