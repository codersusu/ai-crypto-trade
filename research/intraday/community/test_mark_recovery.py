from __future__ import annotations
import unittest
import numpy as np
from mark_recovery import select, fingerprint


class MarkRecovery(unittest.TestCase):
    def test_only_holes(self):
        official = np.tile([100.0, 102.0, 99.0, 101.0], (1440, 1))
        month = official.copy()
        month[:3] = np.nan
        day = official.copy()
        day[1:3] = np.nan
        day[0, 2] = 98.0
        day[3, 1] = 105.0
        official[2] = np.nan
        audit = fingerprint(month)
        new, proof = select(month, day, official)
        self.assertEqual(fingerprint(month), audit)
        self.assertEqual(proof["daily_used"], 1)
        self.assertEqual(proof["api_used"], 1)
        self.assertEqual(proof["remaining"], 1)
        self.assertEqual(proof["monthly_conflicts"], 1)
        self.assertEqual(proof["conflicts"], 2)
        self.assertEqual(proof["conflicting_holes"], 1)
        np.testing.assert_array_equal(new[0], day[0])
        np.testing.assert_array_equal(new[1], official[1])
        self.assertFalse(np.isfinite(new[2]).any())
        np.testing.assert_array_equal(new[3:], month[3:])

    def test_empty(self):
        empty = np.full((1440, 4), np.nan)
        out, report = select(empty, empty, empty)
        self.assertEqual(report["remaining"], 1440)
        self.assertEqual(report["max_delta"], 0)
        self.assertFalse(np.isfinite(out).any())
