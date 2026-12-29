"""Old inventory, partial reductions and adverse billing near the hour."""

import unittest
from credit_timing import exposures, amounts, summary


class FundingAudit(unittest.TestCase):
    def test_fill_at_billing_second_counts_after(self):
        q = exposures([100, 300], [10, -10], [100, 300])
        self.assertEqual(list(q[:, 15]), [0, 10])
        self.assertEqual(list(q[:, 16]), [10, 0])

    def test_reductions_and_independent_price_stress(self):
        q = exposures([101, 114, 200], [10, -3, -7], [100])
        self.assertEqual(q[0, -1], 7)
        z = amounts(q, 0.1, [0.02], [100], [90], [110])
        self.assertAlmostEqual(z.worst.iloc[0], -2.0)
        self.assertAlmostEqual(z.stress_low.iloc[0], -2.2)
        self.assertAlmostEqual(z.best.iloc[0], 0.0)
        self.assertAlmostEqual(z.cash_late.iloc[0], -1.4)

    def test_aggregate_billing_never_charges_both_opposite_positions(self):
        q = exposures([10, 90, 93, 110], [50, -50, -15, 15], [100])
        z = amounts(q, 0.1, [0.01], [10], [10], [10])
        self.assertAlmostEqual(z.worst.iloc[0], -0.50)
        self.assertAlmostEqual(z.best.iloc[0], 0.15)
        result = summary(z, 1000.15, 0.15)
        self.assertEqual(result["count"], 1)
        self.assertAlmostEqual(result["worst"], 999.50)
        self.assertAlmostEqual(result["pay_only"], 1000.0)

    def test_multiple_fill_imbalance_rejected(self):
        with self.assertRaises(AssertionError):
            exposures([100, 150], [9, -8], [120])
        with self.assertRaises(AssertionError):
            exposures([200, 150], [9, -9], [120])

    def test_settlement_at_least_sixteen_seconds_away(self):
        q = exposures([1, 50], [-50, 50], [30])
        z = amounts(q, 0.1, [-0.01], [20], [20], [20])
        self.assertEqual(z.timing_changes.iloc[0], 0)
        self.assertAlmostEqual(z.worst.iloc[0], z.best.iloc[0])
        self.assertAlmostEqual(z.worst.iloc[0], -1.0)


if __name__ == "__main__":
    unittest.main()
