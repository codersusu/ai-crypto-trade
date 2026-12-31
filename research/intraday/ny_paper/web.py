"""Read-only NY8 dashboard. No broker callbacks, order routes or account settings."""

from __future__ import annotations

import argparse
import base64
import hmac
import os
import secrets
import threading
import time
from pathlib import Path

import uvicorn
from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.responses import Response, JSONResponse, PlainTextResponse, HTMLResponse
from starlette.routing import Route

from foundation import Store, ROOT, encode, require, stamp
from report import build

# Expose only the assets needed by the dashboard. Never serve the application
# directory, report snapshots, tests or ledger via a general-purpose file mount.
ASSETS = {
    "/": ("index.html", "text/html"),
    "/app.js": ("app.js", "text/javascript"),
    "/stats.js": ("stats.js", "text/javascript"),
    "/style.css": ("style.css", "text/css"),
}


def policy(preview, nonce=None):
    scripts = f"'nonce-{nonce}'" if nonce else "'self'"
    return (
        "default-src 'none'; base-uri 'none'; form-action 'none'; "
        f"script-src {scripts}; style-src 'self' 'unsafe-inline'; "
        "connect-src 'self'; img-src 'self' data:; font-src 'self';"
        + ("" if preview else " frame-ancestors 'none';")
    )


def summary(data):
    day = data["days"][-1]
    result = day.get("final")
    ticket = day.get("ticket")
    return dict(
        paper_only=True,
        strategy=data["experiment"],
        asof=stamp(data["generated"]),
        day=day["day"],
        stage=data["stage"],
        heartbeat_recent=bool(data["heartbeat"]),
        trading_day_closed=day["closed"],
        universe=day["universe"],
        decision=day["group"],
        scheduled_utc={k: stamp(v) for k, v in day["timing"].items()},
        symbol=ticket["symbol"] if ticket else None,
        side=ticket["side"] if ticket else None,
        mark=day.get("last"),
        stale=day.get("stale"),
        capital=day["capital"],
        balances={m: a["balance"] for m, a in day.get("accounts", {}).items()}
        or day["capital"],
        open_quantities={m: a["qty"] for m, a in day.get("accounts", {}).items()},
        pending_funding=day.get("pending", []),
        risk_review=(result or {}).get("blocked", []),
        paired_days=data["stats"]["all-all"]["volume_error"]["days"],
    )


def page(data, nonce):
    source = (ROOT / "viewer.html").read_text()
    content = encode(data).decode().replace("<", r"\u003c")
    source = source.replace("/*SNAPSHOT*/", content)
    source = source.replace(
        "default-src 'none';", "default-src 'none'; connect-src 'self';"
    )
    source = source.replace("公开行情驱动的离线快照。", "公开行情驱动的只读页面。")
    source = source.replace("快照生成于 ", "数据更新于 ")
    source = source.replace(
        "</html>", (ROOT / "refresh.html").read_text() + "\n</html>"
    )
    # The offline template embeds its scripts. Only authorize the two original
    # scripts in the authenticated legacy response. Leave the template intact.
    return source.replace(
        "script-src 'unsafe-inline'", f"script-src 'nonce-{nonce}'"
    ).replace("<script>", f'<script nonce="{nonce}">')


class Cache:
    def __init__(self, state):
        self.home = state
        self.lock = threading.Lock()
        self.latest = None
        self.until = 0

    def load(self):
        with self.lock:
            if self.latest is None or self.until <= time.monotonic():
                require(self.home.is_dir(), "ledger unavailable")
                self.latest = build(Store(self.home))
                self.until = time.monotonic() + 8
            return self.latest


def create_app(state, *, password=None, preview_host=None):
    """The owner preview is only for the authenticated Cloud preview gateway.
    The public cloud service requires an independent password at startup.
    """
    state = Path(state).expanduser().resolve()
    require(bool(preview_host) != bool(password), "select exactly one access mode")
    if preview_host:
        require(
            preview_host.endswith("--preview.chatgpt.site")
            and "*" not in preview_host
            and not os.getenv("RAILWAY_PROJECT_ID"),
            "owner preview unavailable",
        )
        expected = None
    else:
        require(len(password) >= 20, "missing independent web credential")
        expected = b"Basic " + base64.b64encode(("ny8:" + password).encode("utf-8"))
    cache = Cache(state)

    async def live(request):
        return JSONResponse({"ok": True}, headers={"Cache-Control": "no-store"})

    async def read(request):
        if expected is not None and not hmac.compare_digest(
            request.headers.get("authorization", "").encode("latin-1"), expected
        ):
            return PlainTextResponse(
                "Sign in to view the paper account.",
                status_code=401,
                headers={
                    "WWW-Authenticate": 'Basic realm="NY8 paper", charset="UTF-8"',
                    "Cache-Control": "no-store",
                },
            )
        headers = {
            "Cache-Control": "private, no-store",
            "X-Content-Type-Options": "nosniff",
            "Referrer-Policy": "no-referrer",
            "X-Robots-Tag": "noindex, nofollow",
        }
        if not preview_host:
            headers.update(
                {
                    "X-Frame-Options": "DENY",
                    "Strict-Transport-Security": "max-age=31536000",
                }
            )
        try:
            path = request.url.path
            if path in ASSETS:
                name, mime = ASSETS[path]
                content = await run_in_threadpool(
                    (ROOT / "dashboard" / name).read_bytes
                )
                headers["Content-Security-Policy"] = policy(preview_host)
                return Response(content, media_type=mime, headers=headers)
            data = await run_in_threadpool(cache.load)
            if path == "/api/status":
                return JSONResponse(summary(data), headers=headers)
            if path == "/api/report":
                return Response(
                    encode(data), media_type="application/json", headers=headers
                )
            nonce = secrets.token_urlsafe(24)
            headers["Content-Security-Policy"] = policy(preview_host, nonce)
            return HTMLResponse(page(data, nonce), headers=headers)
        except Exception as ex:
            print("Read-only snapshot unavailable", type(ex).__name__, flush=True)
            return JSONResponse(
                {"error": "snapshot unavailable", "paper_only": True},
                headers=headers,
                status_code=503,
            )

    app = Starlette(
        routes=[Route("/healthz", live, methods=["GET"])]
        + [
            Route(path, read, methods=["GET"])
            for path in (*ASSETS, "/legacy", "/api/status", "/api/report")
        ]
    )
    app.router.redirect_slashes = False
    if preview_host:
        app.add_middleware(
            TrustedHostMiddleware,
            allowed_hosts=[preview_host, "localhost", "127.0.0.1"],
        )
    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--state",
        type=Path,
        required=not os.getenv("NY8_HOME"),
        default=os.getenv("NY8_HOME"),
    )
    parser.add_argument(
        "--owner-preview", action="store_true", help="Cloud owner preview only"
    )
    parser.add_argument("--port", type=int, default=int(os.getenv("PORT", "3000")))
    args = parser.parse_args()
    if args.owner_preview:
        app = create_app(args.state, preview_host=os.getenv("CODEX_PREVIEW_HOST"))
    else:
        app = create_app(args.state, password=os.getenv("NY8_READ_PASSWORD"))
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=args.port,
        access_log=False,
        server_header=False,
        proxy_headers=False,
        limit_concurrency=20,
        timeout_keep_alive=8,
        ws="none",
    )


if __name__ == "__main__":
    main()
