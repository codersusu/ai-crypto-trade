"""Visibility at a decision deadline must be independent of ex post revisions."""

import unittest
import pandas as pd
from field import clock_fit
from premium_clock import BLOCK, FIRST, SYMBOLS
from premium_audit import compare, decision, measure


class PremiumTest(unittest.TestCase):
    def setUp(self):
        t = FIRST
        self.sync = clock_fit(
            pd.DataFrame(
                [
                    dict(sent=t - 1500, recv=t - 1300, server=t - 1380),
                    dict(sent=t + 600, recv=t + 620, server=t + 650),
                ]
            )
        )
        bars = [(t - i * BLOCK, "0.001") for i in [3, 2, 1, 0]]
        self.ref = dict(bars=bars)
        self.row = dict(
            boundary=t,
            symbol=SYMBOLS[0],
            offset=100,
            sent=t + 100,
            recv=t + 410,
            status="ok",
            weight=5,
            size=1,
            elapsed=310,
            sha256="0" * 64,
            bars=bars,
        )

    def test_strict_vs_visible(self):
        r = compare(dict(self.row, bars=self.row["bars"][:-1]), self.ref, self.sync)
        self.assertEqual((r["visible"], r["recognized"]), (1, 0))
        self.assertEqual(r["delay"], 430)
        self.assertEqual(r["uncertainty"], 100)
        self.assertEqual(decision([r], 2000, 100)["recognized"], 0)

    def test_clock_and_outbound_reserve(self):
        r = compare(dict(self.row, recv=FIRST + 1470), self.ref, self.sync)
        d = decision([r], 2000, 500)
        self.assertEqual((d["recognized"], d["lower"], d["upper"]), (1, 0, 1))
        self.assertEqual(decision([r], 2000, 520)["recognized"], 0)

    def test_later_revision_cannot_repair_a_signal(self):
        data = self.row["bars"].copy()
        data[2] = (FIRST - BLOCK, "0.003")
        a = compare(dict(self.row, bars=data), self.ref, self.sync)
        b = compare(
            dict(self.row, offset=1000, sent=FIRST + 1000, recv=FIRST + 1890),
            self.ref,
            self.sync,
        )
        self.assertEqual(a["revisions"], 1)
        self.assertAlmostEqual(a["max_error_bp"], 20.0)
        self.assertEqual(b["delay"], 1930)
        self.assertEqual(decision([a, b], 2000, 100)["revised"], 1)
        self.assertEqual(decision([a, b], 2000, 0)["revised"], 0)

    def test_latest_preliminary_error_and_marker(self):
        from premium_errors import visible_at_deadline

        provisional = self.row["bars"][:-1]
        provisional[2] = (FIRST - BLOCK, "0.010")
        x = compare(dict(self.row, bars=provisional), self.ref, self.sync)
        y = compare(
            dict(self.row, offset=1000, sent=FIRST + 1000, recv=FIRST + 1890),
            self.ref,
            self.sync,
        )
        z = pd.DataFrame([y, x])
        before = visible_at_deadline(z, 2000, 100)
        self.assertEqual(
            (before["visible"], before["confirmed"], before["differs"]), (1, 0, 1)
        )
        self.assertAlmostEqual(before["median_bp"], 30.0)
        after = visible_at_deadline(z, 2000, 0)
        self.assertEqual(
            (after["revised"], after["confirmed"], after["differs"]), (0, 1, 0)
        )
        self.assertAlmostEqual(after["max_bp"], 0.0)

    def test_absence_remains_in_denominator(self):
        r = compare(self.row, self.ref, self.sync)
        z = measure([r])
        self.assertEqual(z.n.max(), 140)
        self.assertEqual(z.recognized.max(), 1)
        self.assertTrue(z[z.group == "major"].recognized.eq(0).all())

    def test_minute_end_alignment(self):
        from premium_compare import minute_rows, at_deadline

        bars = [
            (FIRST - 60000 * i, "0.004" if i in (11, 6, 1) else "0.001")
            for i in range(14, -1, -1)
        ]
        row = minute_rows(dict(self.row, bars=bars))
        self.assertEqual(len(row["bars"]), 4)
        self.assertEqual(row["bars"][0], (FIRST - 3 * BLOCK, "0.004"))
        r = compare(row, self.ref, self.sync)
        self.assertEqual((r["live_rule"], r["recognized"], r["revisions"]), (-1, 1, 3))
        self.assertEqual(at_deadline([r], 10000, 500)["recognized_switch"], 1)

    def test_minute_next_marker_must_exist(self):
        from premium_compare import minute_rows, at_deadline

        bars = [(FIRST - 60000 * i, "-0.005") for i in (11, 6, 1, -1)]
        r = compare(minute_rows(dict(self.row, bars=bars)), self.ref, self.sync)
        x = at_deadline([r], 10000, 100)
        self.assertEqual(x["recognized_switch"], 0)
        self.assertEqual(x["visible_switch"], 1)
        self.assertEqual(x["recognized"], 0)

    def test_thresholds_consistent(self):
        import numpy as np
        from premium_minutes import classify, MISSING

        x = np.array([[0.003] * 3, [-0.003] * 3, [0.00299] * 3, [0.01, np.nan, 0.01]])
        self.assertEqual(classify(x).tolist(), [-1, 1, 0, MISSING])

    def test_same_minute_conflicting_labels_removed(self):
        from premium_minutes import parse
        from io import BytesIO
        from zipfile import ZipFile

        stream = BytesIO()
        with ZipFile(stream, "w") as src:
            src.writestr(
                "a.csv",
                "0,0,.01,0,.001,0,59999\n0,0,.01,0,.002,0,59999\n60000,0,.01,0,.002,0,119999\n",
            )
        x, info = parse(stream, "1970-01-01")
        self.assertNotEqual(x[0], x[0])
        self.assertEqual(x[1], 0.002)
        self.assertEqual((info["available"], info["invalid"]), (1, 2))


class PremiumPanelTest(unittest.TestCase):
    def test_midnight_and_previous_day(self):
        import numpy as np
        from premium_sensitivity import slice_minutes

        days = {10: np.arange(1440) - 1440, 11: np.arange(1440)}
        x = slice_minutes(days, [11], np.array([0, 0, 0]))
        y = slice_minutes(days, [11], np.array([0, 0, 1]))
        self.assertEqual(x.shape, (1, 96, 3))
        self.assertEqual(x[0, 0].tolist(), [-11, -6, -1])
        self.assertEqual(y[0, 1].tolist(), [4, 9, 13])
        self.assertEqual(y[0, -1].tolist(), [1414, 1419, 1423])

    def test_alternative_classification(self):
        import numpy as np
        from premium_sensitivity import classify_changes, N

        ok = np.ones((N * 96, 3), dtype=bool)
        ok[0, 0] = False
        a = np.zeros_like(ok, dtype=int)
        b = np.zeros_like(a)
        a[:8, 0] = [1, -1, 1, 1, 0, 1, -99, 0]
        b[:8, 0] = [0, -1, -1, 0, 1, -99, -1, -99]
        overlap, exceptions, count = classify_changes(ok, {"reference": a, "test": b})
        self.assertEqual((overlap == 0).sum(), 3)
        self.assertEqual(len(exceptions), 8)
        row = count.query("period=='whole' and scenario=='test'").iloc[0]
        self.assertEqual(
            [
                row[k]
                for k in (
                    "retained",
                    "switched",
                    "missed",
                    "added",
                    "unpaired_ref",
                    "unpaired_new",
                )
            ],
            [1] * 6,
        )
        self.assertEqual(row.triggers, 4)
        self.assertEqual(row.common_triggers, 3)

    def test_month_archive_and_missing_minutes(self):
        from premium_grid import parse
        from io import BytesIO
        from zipfile import ZipFile

        buf = BytesIO()
        with ZipFile(buf, "w") as src:
            src.writestr(
                "a.csv", "0,0,.01,0,.001,0,59999\n86400000,0,.01,0,.002,0,86459999\n"
            )
        x, quality = parse(buf, "1970-01")
        self.assertEqual(x.shape, (31, 1440))
        self.assertEqual(x[1, 0], 0.002)
        self.assertEqual(quality["available"], 2)


if __name__ == "__main__":
    unittest.main()
