"""One-time deployment gates. No network or original ledger needed."""

import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

from foundation import Store, Invalid, now, sha, encode
from handover import install, snapshot, eligible

try:
    from launch import application
    from test_web import request
except ModuleNotFoundError as ex:
    if ex.name not in ("starlette", "uvicorn"):
        raise
    application = None


class Transfer(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dest = Path(tmp.name) / "ny8"

    def test_denies_unsafe(self):
        for k in (
            "../a",
            "session/../setting",
            "session/a.txt",
            "health",
            "status",
            "live_mark",
            "config",
            "/start/b",
        ):
            self.assertFalse(eligible(k))
            with self.assertRaises(Invalid):
                install(self.dest, encode(dict(at=now(), records={k: "a"})), "0" * 64)
            self.assertFalse(self.dest.exists())

    def test_empty_invalid(self):
        with self.assertRaises(FileNotFoundError):
            install(self.dest, encode(dict(at=now(), records={})), "0" * 64)
        self.assertFalse(self.dest.exists())

    @patch("handover.check_open")
    def test_only_stopped_source_and_empty_dest(self, _):
        s = Store(self.dest.parent / "old")
        s.put("status", {"pid": 88})
        s.put("identity", {"test": 1})
        with s.lock(), self.assertRaises(Invalid):
            snapshot(s, "")
        body = snapshot(s, "")
        receipt = install(self.dest, body, "")
        self.assertEqual(receipt["digest"], sha(body))
        target = Store(self.dest)
        self.assertIsNone(target.get("status"))
        self.assertEqual(
            target.path("identity").read_bytes(), s.path("identity").read_bytes()
        )
        with self.assertRaises(Invalid):
            install(self.dest, body, "")

    @unittest.skipUnless(application, "web dependencies")
    def test_api_gates(self):
        app = application(
            self.dest,
            "p" * 21,
            threading.Event(),
            {"ready": False},
            "t" * 32,
            now() + 10000,
            "a" * 64,
        )
        self.assertEqual(request(app, "/bootstrap", method="POST")[0], 404)
        self.assertEqual(
            request(app, "/bootstrap", auth="ny8:" + "p" * 21, method="POST")[0], 404
        )
        self.assertEqual(request(app, "/api/report")[0], 401)
        self.assertIn(b'"feed_ready":false', request(app, "/health/observer")[2])
        self.assertFalse(self.dest.exists())
