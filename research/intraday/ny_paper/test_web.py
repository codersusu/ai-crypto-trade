"""Read-only web access tests, optional for the standalone paper worker."""

import asyncio
import base64
import json
import os
import re
import secrets
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from foundation import Store, Invalid, START
from paper import identity, current_build
from ledger import initial

try:
    from web import create_app
except ModuleNotFoundError as e:
    if e.name not in ("starlette", "uvicorn"):
        raise
    create_app = None


def request(app, path="/", auth=None, method="GET", host="localhost"):
    response = []
    headers = [(b"host", host.encode("ascii"))]
    if auth is not None:
        headers.append((b"authorization", b"Basic " + base64.b64encode(auth.encode())))
    scope = dict(
        type="http",
        asgi={"version": "3.0"},
        http_version="1.1",
        method=method,
        scheme="https",
        path=path,
        query_string=b"",
        headers=headers,
        server=(host, 443),
        client=("127.0.0.1", 31000),
        root_path="",
    )

    async def receive():
        return dict(type="http.request", body=b"", more_body=False)

    async def send(item):
        response.append(item)

    asyncio.run(app(scope, receive, send))
    h = response[0]
    return h["status"], dict(h["headers"]), b"".join(x["body"] for x in response[1:])


@unittest.skipUnless(create_app, "install web-requirements.txt for the dashboard")
class WebAccess(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.state = Path(tmp.name)
        s = Store(self.state)
        identity(s)
        s.put(
            "start/" + str(START),
            dict(day=str(START), capital=initial(), build=current_build()),
        )
        self.read = secrets.token_urlsafe(27)
        self.app = create_app(self.state, password=self.read)

    def test_requires_an_access_control(self):
        for pwd in (None, "", "short"):
            with self.assertRaises(Invalid):
                create_app(self.state, password=pwd)
        for host in ("example.org", "*--preview.chatgpt.site"):
            with self.assertRaises(Invalid):
                create_app(self.state, preview_host=host)
        with patch.dict(os.environ, RAILWAY_PROJECT_ID="test"):
            with self.assertRaises(Invalid):
                create_app(self.state, preview_host="example--preview.chatgpt.site")

    def test_private_routes_share_one_basic_challenge(self):
        for path in (
            "/",
            "/style.css",
            "/stats.js",
            "/app.js",
            "/legacy",
            "/api/status",
            "/api/report",
        ):
            for wrong in (None, "ny8:wrong", "notny8:" + self.read):
                code, headers, data = request(self.app, path, wrong)
                self.assertEqual(code, 401)
                self.assertIn(b"www-authenticate", headers)
                self.assertNotIn(b"BOOK", data)

    def test_dashboard_does_not_embed_or_load_the_ledger(self):
        files = {
            "/": ("index.html", b"text/html"),
            "/style.css": ("style.css", b"text/css"),
            "/app.js": ("app.js", b"text/javascript"),
            "/stats.js": ("stats.js", b"text/javascript"),
        }
        with (
            TemporaryDirectory() as tmp,
            patch("web.ROOT", Path(tmp)),
            patch("web.build") as build,
        ):
            assets = Path(tmp) / "dashboard"
            assets.mkdir()
            for path, (name, mime) in files.items():
                fixture = ("fixture " + name).encode()
                (assets / name).write_bytes(fixture)
                code, headers, data = request(self.app, path, "ny8:" + self.read)
                self.assertEqual(code, 200)
                self.assertEqual(data, fixture)
                self.assertTrue(headers[b"content-type"].startswith(mime))
                self.assertIn(b"no-store", headers[b"cache-control"])
                self.assertEqual(headers[b"x-content-type-options"], b"nosniff")
                policy = headers[b"content-security-policy"]
                self.assertIn(b"script-src 'self';", policy)
                self.assertIn(b"style-src 'self' 'unsafe-inline';", policy)
                self.assertIn(b"connect-src 'self';", policy)
                self.assertIn(b"frame-ancestors 'none';", policy)
            build.assert_not_called()

    def test_production_dashboard_assets(self):
        for path, marker in (
            ("/", b'src="/app.js"'),
            ("/app.js", b"/api/report"),
            ("/stats.js", b"export function summarize"),
            ("/style.css", b".metrics"),
        ):
            status, _, body = request(self.app, path, "ny8:" + self.read)
            self.assertEqual(status, 200)
            self.assertIn(marker, body)
            self.assertNotIn(self.read.encode(), body)

    def test_json_and_legacy_report(self):
        for path in ("/api/status", "/api/report", "/legacy"):
            code, headers, data = request(self.app, path, "ny8:" + self.read)
            self.assertEqual(code, 200)
            self.assertIn(b"no-store", headers[b"cache-control"])
            self.assertNotIn(self.read.encode(), data)
            self.assertIn(b"BOOK", data)
            if path != "/legacy":
                report = json.loads(data)
                self.assertIn("days" if path == "/api/report" else "paper_only", report)
                continue
            policy = headers[b"content-security-policy"]
            nonce = re.search(rb"script-src 'nonce-([^']+)'", policy)[1]
            self.assertEqual(data.count(b'<script nonce="' + nonce + b'">'), 2)
            self.assertNotIn(b"script-src 'unsafe-inline'", data)
            self.assertNotIn(nonce, request(self.app, path, "ny8:" + self.read)[2])

    def test_no_trading_or_download_of_private_files(self):
        for path in (
            "/order",
            "/api/orders",
            "/state",
            "/.env",
            "/status.json.gz",
            "/api/config",
            "/dashboard/index.html",
            "/dashboard/../web.py",
            "/index.html",
            "/style.css/",
            "/app.js.map",
            "/test_web.py",
        ):
            self.assertEqual(request(self.app, path, "ny8:" + self.read)[0], 404)
        for method in ("POST", "PATCH", "DELETE", "PUT"):
            for path in ("/", "/app.js", "/api/status", "/legacy"):
                self.assertEqual(request(self.app, path, method=method)[0], 405)
        self.assertEqual(request(self.app, "/healthz")[2], b'{"ok":true}')

    def test_preview_hosts(self):
        name = "example--preview.chatgpt.site"
        with patch.dict(os.environ, RAILWAY_PROJECT_ID=""):
            a = create_app(self.state, preview_host=name)
        self.assertEqual(request(a, host="example.org")[0], 400)
        self.assertEqual(request(a, "/legacy", host=name)[0], 200)


if __name__ == "__main__":
    unittest.main()
