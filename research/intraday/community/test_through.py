from pathlib import Path
import tempfile
import unittest
import zipfile

import numpy as np

from execution import DAY
from recipes import Signals
from through_data import resting, scan
from through_model import run, conditions


class Opposite(unittest.TestCase):
    def setUp(self):
        self.b = np.tile(np.array([10_000_000] * 4 + [100_000], dtype="i4"), (DAY, 1))
        self.y = np.tile(
            np.array([1000, 1e6, 5, -1, 0, 0, 1010, 990, 1000, 0], dtype="f8"),
            (1440, 1),
        )
        self.raw = resting(self.y[:, 0])
        self.cost = np.full(1440, 4.0)
        e = np.empty(0, dtype="i4")
        self.long = Signals(np.array([[120.0, 1, 0, 0, 0, 0, 0]]), e, e)
        self.short = Signals(np.array([[120.0, -1, 0, 0, 0, 0, 0]]), e, e)

    def simulate(self, mode="signed_second", book=None):
        return run(book or self.long, self.b, self.y, self.cost, 0, 1, self.raw, mode)

    def records(self, observations, has_rpi=False):
        header = "id,price,qty,quote_qty,time,is_buyer_maker" + (
            ",is_rpi_trade" if has_rpi else ""
        )
        lines = [header]
        for j, (ms, p, q, flag, rpi) in enumerate(observations):
            row = f"{j + 31},{p},{q},{q * p},{ms},{str(flag).lower()}"
            lines.append(row + ("," + str(rpi).lower() if has_rpi else ""))
        with tempfile.TemporaryDirectory() as where:
            archive = Path(where) / "sample.zip"
            with zipfile.ZipFile(archive, "w") as f:
                f.writestr("prints.csv", "\n".join(lines) + "\n")
            return scan(archive, Path(where), 0, self.raw[:1])

    def test_skip_wrong_side_or_time_and_ties(self):
        p, b, r = self.records(
            [
                (2000, 999, 11, True, False),
                (2001, 999, 5, False, False),
                (2002, 999.8, 12, True, False),
                (2123, 999, 1.3, True, False),
                (2123, 999, 0.2, True, False),
                (2999, 998, 2.1, True, False),
                (3000, 998, 10, True, False),
                (57000, 1001, 20, False, False),
            ]
        )
        self.assertEqual(b[0, 6], 8)
        self.assertEqual(r["at_arrival"], 1)
        self.assertEqual(r["rpi_field"], 0)
        np.testing.assert_array_equal(p[0, 0], [9998000, 2123, 150000000, 360000000])
        self.assertEqual(p[0, 1, 1], 57000)

    def test_rpi_and_last_millisecond(self):
        p, b, r = self.records(
            [(3101, 1001, 4, False, True), (56999, 1002, 12, False, False)], True
        )
        np.testing.assert_array_equal(
            p[0, 1], [10002000, 56999, 1200000000, 1200000000]
        )
        self.assertEqual(r["excluded_rpi"], 1)
        self.assertEqual(b[0, 4], 16)

    def test_lot_and_cap(self):
        self.raw[120, 0, 1:] = [2390, 59999999, 1400000000]
        self.assertEqual(self.simulate()[1].lots.iloc[0], 140)
        self.assertEqual(self.simulate("signed_ms")[1].lots.iloc[0], 5)
        self.assertEqual(self.simulate("all_printed")[1].lots.iloc[0], 250)
        d, r, f, c, s, o = self.simulate()
        self.assertEqual(s["submitted"], 1)
        self.assertEqual(s["first_penetration"], 1)
        self.assertEqual(r.entry.iloc[0], 7202)
        self.assertAlmostEqual(r.entry_px.iloc[0], 999.8)
        self.assertAlmostEqual(f.fee.iloc[0], 0.0)
        self.assertAlmostEqual(f.fee.iloc[-1], 0.14 * 999.9 * 0.0004)

    def test_no_fill_if_no_trade_and_reject_cross(self):
        self.assertEqual(self.simulate()[-1][0], -2)
        self.b[7201, 3] = 9998000
        self.raw[120, 0, 1:] = [55001, 10**9, 10**9]
        self.assertEqual(self.simulate()[-1][0], -3)

    def test_short_late_partial(self):
        self.raw[120, 1, 1:] = [56999, 10**9, 10**9]
        d, r, f, c, s, o = self.simulate(book=self.short)
        self.assertEqual(s["cancel_lag"], 1)
        self.assertEqual(r.entry.iloc[0], 7256)
        self.assertAlmostEqual(r.entry_px.iloc[0], 1000.20)
        self.assertEqual(r.lots.iloc[0], 100)

    def test_first_ms_below_step(self):
        self.raw[120, 0, 1:] = [2510, 9999999, 100000000]
        self.assertEqual(self.simulate("signed_ms")[-1][0], -1)
        self.assertEqual(self.simulate()[1].lots.iloc[0], 10)
        with self.assertRaises(AssertionError):
            conditions(np.array([[1, 2000, 1, 1]]), "signed_ms")
