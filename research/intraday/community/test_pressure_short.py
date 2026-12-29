"""Short-file tests for the unchanged minute and cooldown definitions."""

from __future__ import annotations

import unittest
import pandas as pd
import numpy as np
from pressure_short import build, END


class TestShort(unittest.TestCase):
    def test_event_must_be_public_and_can_be_suppressed_by_prior_minute(self):
        x = pd.DataFrame(
            {
                "coin": ["ETH"] * 8 + ["BTC"],
                "minute": END * 1440
                + np.array([-1, 11, 61, 72, 133, 1439, 1441, 1500, 70]),
                "cash": [1e6, 1e6, -1e6, 2e6, -1e6, 1e6, 1e6, 1e6, 1e6],
            }
        )
        (i, sgn), plan = build(x, END, 1)
        np.testing.assert_array_equal(i, [134])
        np.testing.assert_array_equal(sgn, [-1])
        np.testing.assert_array_equal(plan.tickets[:, 1], [1])
        np.testing.assert_array_equal(plan.long_close, [194])

    def test_original_threshold_and_seller_continuation(self):
        x = pd.DataFrame(
            {
                "coin": ["ETH"] * 3,
                "minute": END * 1440 + np.array([60, 121, 199]),
                "cash": [1e6, 1e6 - 0.01, -1e6],
            }
        )
        (i, sgn), plan = build(x, END, 1)
        np.testing.assert_array_equal(i, [61, 200])
        np.testing.assert_array_equal(plan.tickets[:, 1], [-1, 1])
        np.testing.assert_array_equal(plan.short_close, [121, 260])


if __name__ == "__main__":
    unittest.main()
