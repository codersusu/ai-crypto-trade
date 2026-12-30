"""Read-only web access tests, optional for the standalone paper worker."""

import asyncio
import base64
import os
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

    def test_private_status_and_html(self):
        for path in ("/", "/api/status", "/api/report"):
            for wrong in (None, "ny8:wrong", "notny8:" + self.read):
                code, headers, data = request(self.app, path, wrong)
                self.assertEqual(code, 401)
                self.assertIn(b"www-authenticate", headers)
                self.assertNotIn(b"BOOK", data)
            code, headers, data = request(self.app, path, "ny8:" + self.read)
            self.assertEqual(code, 200)
            self.assertIn(b"no-store", headers[b"cache-control"])
            self.assertNotIn(self.read.encode(), data)
            self.assertIn(b"BOOK", data)

    def test_no_trading_or_download_of_private_files(self):
        for path in (
            "/order",
            "/api/orders",
            "/state",
            "/.env",
            "/status.json.gz",
            "/api/config",
        ):
            self.assertEqual(request(self.app, path)[0], 404)
        for method in ("POST", "PATCH", "DELETE", "PUT"):
            self.assertEqual(request(self.app, "/api/status", method=method)[0], 405)
        self.assertEqual(request(self.app, "/healthz")[2], b'{"ok":true}')

    def test_preview_hosts(self):
        name = "example--preview.chatgpt.site"
        with patch.dict(os.environ, RAILWAY_PROJECT_ID=""):
            a = create_app(self.state, preview_host=name)
        self.assertEqual(request(a, host="example.org")[0], 400)
        self.assertEqual(request(a, host=name)[0], 200)


if __name__ == "__main__":
    unittest.main()
