"""Event timing, release parser and direction checks."""

import unittest
from datetime import date
import numpy as np
import pandas as pd
from macro_data import body, bp, links, fed, cpi
from macro_replay import directions, calendar, release_clock, schedule


class Releases(unittest.TestCase):
    def test_source_links(self):
        x = links(
            "FOMC",
            '<a href="/newsevents/pressreleases/monetary20230503a.htm">HTML</a><a href="/newsevents/pressreleases/monetary20230503a1.htm">PDF</a>',
        )
        self.assertEqual(list(x), [date(2023, 5, 3)])

    def test_midweek_and_dst(self):
        row = {
            "day": "2024-03-12",
            "utc": "2024-03-12T12:30:00+00:00",
            "local": "2024-03-12T08:30:00-04:00",
        }
        x, y = release_clock(row, False), release_clock(row, True)
        self.assertEqual(x - y, 7 * 1440 - 60)
        self.assertEqual(y % 1440, 13 * 60 + 30)

    def test_rates(self):
        self.assertEqual(
            [bp(k) for k in ["0", "1/4", "3 1/2", "4-3/4"]], [0, 25, 350, 475]
        )
        s = body(
            "June 12, 2024 Federal Reserve issues FOMC statement For release at 2:00 p.m. EDT. target range for the federal funds rate by 1/4 percentage point to 3‑3/4 to 4 percent"
        )
        t, lo, hi = fed(s, date(2024, 6, 12))
        self.assertEqual((lo, hi, t.tzname()), (375, 400, "EDT"))
        with self.assertRaises(AssertionError):
            fed(s.replace("EDT", "EST"), date(2024, 6, 12))

    def test_cpi(self):
        s = "This is embargoed until 8:30 a.m. (ET) Friday, July 12, 2024 Consumer Price Index"
        t, _, _ = cpi(s, date(2024, 7, 12))
        self.assertEqual((t.hour, t.minute), (8, 30))
        with self.assertRaises(AssertionError):
            cpi(s, date(2024, 7, 11))

    def test_coverage(self):
        rows = calendar()
        self.assertEqual(sum(r["kind"] == "CPI" for r in rows), 70)
        for r in rows:
            self.assertEqual(
                release_clock(r, False) // 1440 - release_clock(r, True) // 1440, 7
            )

    def test_no_future_direction(self):
        x = np.ones((80, 9))
        x[0, 3] = 2
        x[59, 3] = 0.5
        a = {r[0]: r[-1] for r in directions(x, 0, "CPI", None)}
        self.assertEqual(a["CPI_FIRST_FOLLOW"], 1)
        self.assertEqual(a["CPI_WAIT_FOLLOW"], 1)
        self.assertEqual(a["CPI_HOUR_FOLLOW"], -1)
        x[1] = np.nan
        b = {r[0]: r[-1] for r in directions(x, 0, "CPI", None)}
        self.assertEqual(b["CPI_FIRST_FOLLOW"], 1)
        self.assertEqual(b["CPI_WAIT_FOLLOW"], 1)
        self.assertEqual(b["CPI_HOUR_FOLLOW"], 0)

    def test_decision_branch(self):
        x = np.ones((80, 9))
        x[14, 3] = 1.01
        for paused in (False, True, None):
            a = {r[0]: r[-1] for r in directions(x, 0, "FOMC", paused)}
            self.assertEqual(a["FED_UP"], -1)
            self.assertEqual(a["FED_FADE"], -a["FED_FOLLOW"])
            if paused is None:
                self.assertNotIn("FED_PAUSE", a)
            else:
                self.assertEqual(a["FED_PAUSE"], -int(paused))
        x[15:, :] = np.nan
        self.assertEqual(next(directions(x, 0, "FOMC", True))[-1], -1)

    def test_exits(self):
        v = schedule(pd.DataFrame({"minute": [30, 1440, 2000], "side": [0, -1, 1]}), 60)
        self.assertEqual(v.short_close.tolist(), [1500, 2060])
        self.assertEqual(v.tickets[:, 1].tolist(), [-1.0, 1.0])
