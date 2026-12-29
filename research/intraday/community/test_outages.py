from unittest import TestCase
import pandas as pd
from outages import overlaps, delay, bounds


class TestDelay(TestCase):
    def test_event_clock(self):
        a, b = bounds()
        self.assertEqual(b - a, 51900)
        t = pd.DataFrame(
            dict(entry=[a - 2, a - 1, a + 1, b], exit=[a - 1, a, b, b + 1])
        )
        f = pd.DataFrame(
            dict(second=[a - 1, a, b, b + 1], request=[a - 1, a, b - 1, b])
        )
        z = overlaps(t, f, a, b)
        self.assertEqual((z["positions"], z["requests"], z["fills"]), (2, 2, 1))

    def test_outcome_in_both_directions(self):
        t = pd.DataFrame(
            dict(
                entry=[0] * 4,
                exit=[61, 14001, 14401, 301],
                close_request=[1, 13940, 14400, 1],
                exit_wait=[60, 61, 1, 300],
                reason=[3, 3, 1, 3],
                first_partial=[-1, -1, -1, 240],
                side=[1, -1, -1, -1],
                stop=[100.0, 100.0, -1.0, 100.0],
                exit_px=[99.95, 100.15, 105.0, 120.0],
            )
        )
        out = delay(t)
        self.assertEqual(
            (out["stops"], out["over_60"], out["over_300"], out["over_4h"]),
            (2, 2, 0, 1),
        )
        self.assertAlmostEqual(out["stop_mean_bp"], 10.0)
        self.assertAlmostEqual(out["stop_max_bp"], 15.0)
        t.loc[2, "close_request"] += 1
        with self.assertRaises(AssertionError):
            delay(t)
