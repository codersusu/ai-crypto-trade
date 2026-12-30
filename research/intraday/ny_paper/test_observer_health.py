"""Synthetic, disposable health ledgers. No network or running worker needed."""

import json
import unittest
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from foundation import M, SPEC, START, Store, decision, target
from observer_health import inspect_state


class ObserverHealthTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name)
        self.s = Store(self.home)
        self.day = START
        self.entry = target(self.day)
        self.exit = target(self.day, True)
        self.root = f"session/{self.day}"

    def check(self, n, stage="idle", age=0):
        self.s.put("health", dict(stage=stage, detail="SECRET"), replace=True)
        self.s.put("status", dict(at=n - age), replace=True)
        with patch("observer_health.now", return_value=n):
            out = inspect_state(str(self.home))
        self.assertNotIn("SECRET", json.dumps(out))
        self.assertNotIn(str(self.home), json.dumps(out))
        self.assertEqual(out["ok"], not out["issues"])
        return out

    def start(self):
        self.s.put("identity", dict(spec=SPEC))
        self.s.put(f"start/{self.day}", dict(day=str(self.day)))

    def hold(self):
        self.start()
        self.s.put(
            f"decision/{self.day}", dict(reason="major", selected=dict(symbol="SECRET"))
        )
        x = dict(lots=1, status="filled")
        self.s.put(f"{self.root}/book/{self.entry}", x)
        self.s.put(f"{self.root}/leg/{self.entry}", dict(orders=dict(BOOK=x)))

    def test_empty(self):
        self.assertFalse(inspect_state(self.home / "absent")["ok"])
        self.assertFalse(inspect_state(self.home)["ok"])
        self.assertFalse(list(self.home.iterdir()))

    def test_idle_heartbeat_and_worker(self):
        self.s.put("identity", dict(spec=SPEC))
        n = decision(START) - 60 * M
        self.assertTrue(self.check(n)["ok"])
        self.assertIn("heartbeat_stale", self.check(n, age=45000)["issues"])
        self.assertIn("worker_retry", self.check(n, "retry")["issues"])
        self.assertIn("worker_stalled", self.check(n + 20 * M)["issues"])
        self.assertIn("missed_entry", self.check(self.entry)["issues"])
        self.assertEqual(self.check(n, "SECRET")["stage"], "unknown")

    def test_weekend_flat(self):
        self.day += timedelta(days=2)
        self.start()
        self.s.put(f"result/{self.day}", dict(reason="no_signal"))
        out = self.check(target(self.day + timedelta(days=1)))
        self.assertTrue(out["ok"] and out["closed"])
        self.assertEqual(out["day"], str(self.day))

    def test_missing_and_risk(self):
        self.start()
        self.s.put(
            f"result/{self.day}",
            dict(
                reason="missed_window",
                blocked=["SECRET"],
                pending=[self.entry],
                risk=dict(SECRET=dict(partial_unknown=True)),
            ),
        )
        self.assertEqual(
            self.check(self.exit)["issues"],
            ["funding_pending", "missed_entry", "risk_blocked", "risk_incomplete"],
        )

    def test_holding_then_overdue(self):
        self.hold()
        n = self.entry + 5 * M
        self.assertIn("mark_stale", self.check(n, "holding")["issues"])
        self.s.put("live_mark", dict(root=self.root, last=dict(E=n - 1800), marks={}))
        out = self.check(n, "holding")
        self.assertTrue(out["ok"] and not out["closed"])
        self.assertEqual(out["mark_age_s"], 1.8)
        out = self.check(self.exit + 6 * M, "holding")
        self.assertTrue(
            {"mark_stale", "missed_exit", "exit_overdue", "unsettled"}
            <= set(out["issues"])
        )

    def test_live_risk_funding(self):
        self.hold()
        n = self.entry + 5 * M
        self.s.put(
            "live_mark",
            dict(
                root=self.root,
                last=dict(E=n),
                marks=dict(SECRET=dict(warn=True)),
                funding_issue="SECRET",
                pending=[self.entry],
            ),
        )
        self.assertEqual(
            self.check(n, "holding")["issues"],
            ["funding_error", "funding_pending", "risk_warning"],
        )

    def test_corruption(self):
        self.start()
        self.s.path("identity").write_bytes(b"SECRET")
        self.assertEqual(self.check(self.entry)["issues"], ["state_invalid"])
