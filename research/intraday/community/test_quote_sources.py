"""Tests of observation and holding-period boundaries for sampled books."""

import unittest
import numpy as np
from book_evidence import occupancy


class Occupied(unittest.TestCase):
    def test_release_minute(self):
        ans = occupancy(np.array([0, 15, 30, 60, 75]), [1, 1, 1, 1, 1], 60)
        self.assertEqual(ans.tolist(), [True, False, False, False, True])

    def test_no_entry_does_not_reserve(self):
        ans = occupancy(np.array([45, 60, 75]), [0, 1, 1], 240)
        self.assertEqual(ans.tolist(), [False, True, False])

    def test_before_midnight(self):
        ans = occupancy(np.array([1140, 1200, 1215]), [0, 1, 1], 240)
        self.assertFalse(ans.any())
        self.assertTrue(occupancy(np.array([1185]), [1], 240)[0])

    def test_duplicate_clock_raises(self):
        with self.assertRaises(AssertionError):
            occupancy(np.array([30, 30]), [1, 1], 15)
