"""Calendar boundaries for first documentary evidence and variable fee attribution."""

import unittest
from datetime import date

import numpy as np

from fee_window import D0, DAYS, FIRST, LAST, SWITCH, scan
from rank_launch import CAL, EVIDENCE, starts


class Dates(unittest.TestCase):
    def test_wait_until_next_utc_day(self):
        self.assertEqual(len(starts()), 3)
        for k, i in starts().items():
            self.assertEqual(CAL[i - 1].date(), date.fromisoformat(EVIDENCE[k]))
            self.assertEqual((CAL[i].date() - CAL[i - 1].date()).days, 1)

    def test_first_day_is_charged_at_new_rate(self):
        a = np.zeros(DAYS)
        i = (FIRST - D0).days
        a[i - 1 : i + 2] = [100, 200, 300]
        saved, nav = scan(a, 950, 1)
        np.testing.assert_allclose(saved[:3], [0.01, 0.03, 0.06])
        np.testing.assert_allclose(nav[:3], [950.01, 950.03, 950.06])

    def test_new_rate_on_last_allowable_day(self):
        a = np.zeros(DAYS)
        a[(LAST - D0).days] = 1000
        saved, _ = scan(a, 1000, 1)
        self.assertTrue(np.all(saved == 0))
        self.assertEqual(SWITCH[-1].date(), LAST)

    def test_discount_on_both_sides_of_change(self):
        a = np.zeros(DAYS)
        a[0], a[-1] = 2000, 3000
        saved, nav = scan(a, 999.7, 0.9)
        np.testing.assert_allclose(saved, 0.43)
        np.testing.assert_allclose(nav, 1000.13)


if __name__ == "__main__":
    unittest.main()
