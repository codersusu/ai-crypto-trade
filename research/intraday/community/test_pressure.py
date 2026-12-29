from unittest import TestCase
import numpy as np
import pandas as pd
from pressure import visible, adapt, movement, config
from cascade_events import book


class Pressure(TestCase):
    def setUp(self):
        self.x = np.ones((4 * 1440, 9))
        self.x[:, 5] = 100.0
        self.x[:, 8] = 51.0
        self.minute = 2 * 1440

    def test_strict_reset_and_direction(self):
        t = self.minute
        ix = [t + 60, t + 120, t + 181, t + 241, t + 302, t + 800]
        self.x[ix, 8] = [90.0, 5.0, 20.0, 32.0, 70.0, 3.0]
        i, side, c = visible(self.x, 2, 3, days=2)
        self.assertEqual(list(i - t), [61, 182, 303, 801])
        self.assertEqual(list(side), [-1, 1, -1, 1])
        self.assertEqual(c[0], 2.0)
        b = book((i, side), False, 60, len(self.x))
        np.testing.assert_array_equal(b.tickets[:, 1], [1, -1, 1, -1])
        np.testing.assert_array_equal(b.long_close, i + 60)

    def test_causality(self):
        self.x[self.minute + 120, 8] = 100.0
        left = visible(self.x, 2, 3, 2)
        self.x[self.minute + 500 :, 8] = 0.0
        right = visible(self.x, 2, 4, 2)
        self.assertEqual(left[0][0], right[0][0])
        self.assertEqual(left[2][0], right[2][0])
        self.assertEqual(right[2][1], 100.0)

    def test_empty_and_boundaries(self):
        end = 4 * 1440
        self.x[end - 1, 8] = 100.0
        self.x[self.minute + 60, 8] = 99.0
        self.x[self.minute + 60, 4] = 0.0
        self.assertEqual(len(visible(self.x, 2, 4, 2)[0]), 0)

    def test_calendar_translation(self):
        t = pd.DataFrame({"minute": [1350, 1440, 1505], "reversal": [1, 1, -1]})
        i, s = adapt(t, 1)
        self.assertEqual(list(i), [0, 65])
        self.assertEqual(list(s), [1, -1])
        f = pd.DataFrame({"second": [4, 3604], "lots": [12, -12]})
        self.assertEqual(movement(f, 1), movement(f.assign(second=f.second + 86400), 0))

    def test_cost(self):
        fee = np.array([4.0, 2.75])
        a, b = config(fee, "standard")
        self.assertEqual((a.delay, a.cost), (10, 1))
        np.testing.assert_array_equal(b, fee)
        a, b = config(fee, "gross")
        self.assertEqual(a.cost, 0)
        np.testing.assert_array_equal(b, [0.0, 0.0])
