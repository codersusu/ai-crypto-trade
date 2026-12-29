from types import SimpleNamespace
import unittest
import numpy as np
from public_data import D0
import repair_data as archive
from repair_replay import renew, acceptable_raw


class Correct(unittest.TestCase):
    def test_require_minute_identity(self):
        r = dict(
            trades_valid=1440, trades_unmatched=0, trades_mismatch=0, trades_active=124
        )
        source = dict(
            invalid=0,
            pre=0,
            post=0,
            reverse=0,
            duplicates=0,
            reverse_id=0,
            aggregate_gaps=5,
            status="ok",
        )
        self.assertTrue(acceptable_raw(SimpleNamespace(**r), source))
        for name, value in (("duplicates", 1), ("reverse_id", 1), ("status", "empty")):
            self.assertFalse(
                acceptable_raw(SimpleNamespace(**r), dict(source, **{name: value}))
            )
        for name, value in (
            ("trades_valid", 1439),
            ("trades_active", 0),
            ("trades_mismatch", 1),
            ("trades_unmatched", 1),
        ):
            self.assertFalse(
                acceptable_raw(SimpleNamespace(**dict(r, **{name: value})), source)
            )

    def setUp(self):
        self.z = np.zeros((1440, 14))
        self.z[7, :9] = [100, 110, 95, 101, 2, 201, 3, 1, 101]
        self.b = self.z[:, :9].copy()
        self.a = np.zeros((86400, 5), "i4")
        self.a[422] = [1_000_000, 1_100_000, 950_000, 1_010_000, 201]
        self.m = SimpleNamespace(
            days=1,
            seconds=np.zeros_like(self.a),
            moments=np.zeros((1440, 3)),
            profile=np.zeros((1, 2)),
        )
        self.meta = dict(
            kind="trades",
            invalid=0,
            pre=0,
            post=0,
            aggregate_gaps=0,
            reverse=0,
            duplicates=0,
            reverse_id=0,
        )

    def test_strict_raw(self):
        self.assertEqual(archive.evaluate(self.b, self.z, self.meta)["eligible"], 1)
        self.z[7, 4] += 0.1
        self.assertEqual(archive.evaluate(self.b, self.z, self.meta)["eligible"], 0)
        self.assertEqual(
            archive.evaluate(self.b, self.z, dict(self.meta, kind="aggTrades"))[
                "eligible"
            ],
            1,
        )

    def test_mismatch_and_absence(self):
        self.z[7, 3] += 0.02
        self.assertEqual(archive.conflicts(self.b, self.z)["close_gt1"].sum(), 1)
        self.assertEqual(
            archive.evaluate(self.b, self.z, dict(self.meta, kind="aggTrades"))[
                "eligible"
            ],
            0,
        )
        self.z[:] = 0
        self.assertEqual(archive.conflicts(self.b, self.z)["missing"].sum(), 1)
        self.assertEqual(archive.evaluate(self.b, self.z, self.meta)["eligible"], 0)

    def test_verify_ids(self):
        for issue in (
            "pre",
            "post",
            "reverse",
            "reverse_id",
            "aggregate_gaps",
            "duplicates",
        ):
            self.assertEqual(
                archive.evaluate(self.b, self.z, dict(self.meta, **{issue: 1}))[
                    "eligible"
                ],
                0,
            )

    def test_replace(self):
        self.z[7, 10] = 20000
        out = renew(self.m, D0, self.a, self.z, np.ones(100))
        self.assertEqual(out["new"], 1)
        self.assertEqual(self.m.seconds[422, 4], 201)
        self.assertEqual(self.m.moments[7, 2], 20000)
        self.assertTrue(np.all(self.m.profile > 0))
        self.assertEqual(self.m.seconds[421, 0], 0)

    def test_coverage(self):
        self.a[60, 0:4] = 10000
        with self.assertRaises(AssertionError):
            renew(self.m, D0, self.a, self.z, np.ones(100))

    def test_marked_conflict(self):
        self.z[7, 13] = 1
        with self.assertRaises(AssertionError):
            renew(self.m, D0, self.a, self.z, np.ones(100))
