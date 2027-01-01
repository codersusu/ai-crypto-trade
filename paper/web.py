"""Password-protected dashboard. No broker code, trading controls or writable API."""

import hashlib
import hmac
import json
import os
import secrets
import threading
import time
from collections import defaultdict, deque
from contextlib import contextmanager
from pathlib import Path

import psycopg
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from psycopg.rows import dict_row

from . import BANK, BOOKS, DAY, HOUR
from .db import READ_ROLE, connect, run_id

STATIC = Path(__file__).with_name("static")
COOKIE = "paper_session"
TTL = 12 * 3600
app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
lock = threading.Lock()
attempts = defaultdict(deque)


def private():
    return os.environ.get("PAPER_LOCAL_HTTP") != "1" or bool(os.getenv("RAILWAY_PROJECT_ID"))


def password():
    value = os.getenv("DASHBOARD_PASSWORD", "")
    if len(value) < 20 or len(value) > 256:
        raise HTTPException(503, "登录信息待配置")
    return value.encode()


def signature(token):
    return hmac.new(
        password(), ("session|" + run_id() + "|" + token).encode(), hashlib.sha256
    ).hexdigest()


def authenticated(req):
    raw = req.cookies.get(COOKIE, "")
    if not raw.isascii() or len(raw) > 160:
        return False
    try:
        until, nonce, tag = raw.split(".")
        return time.time() < int(until) <= time.time() + TTL + 1 and hmac.compare_digest(
            tag, signature(until + "." + nonce)
        )
    except ValueError:
        return False


def same_origin(req):
    expected = os.getenv("DASHBOARD_ORIGIN", "").rstrip("/")
    if not expected:
        expected = ("https://" if private() else "http://") + req.headers.get("host", "")
    if (
        req.headers.get("origin") != expected
        or req.headers.get("sec-fetch-site", "same-origin") != "same-origin"
    ):
        raise HTTPException(403, "来源校验失败")


def count_attempt(req):
    now = time.time()
    host = req.client.host if req.client else "unknown"
    ip = req.headers.get("x-forwarded-for", host).split(",")[-1].strip()[:64]
    with lock:
        if len(attempts) > 1500:
            for k in list(attempts):
                if not attempts[k] or attempts[k][-1] <= now - 300:
                    del attempts[k]
        for k, cap in (("*", 100), (ip, 10)):
            q = attempts[k]
            while q and q[0] <= now - 300:
                q.popleft()
            if len(q) >= cap:
                raise HTTPException(429, "尝试次数过多，请稍后重试")
            q.append(now)


@app.middleware("http")
async def boundary(request: Request, call_next):
    path = request.url.path
    try:
        if path.startswith("/api/") and not authenticated(request):
            response = JSONResponse({"detail": "请重新登录"}, status_code=401)
        else:
            response = await call_next(request)
    except (psycopg.Error, OSError):
        response = JSONResponse({"detail": "数据库暂时不可用"}, status_code=503)
    response.headers.update(
        {
            "Content-Security-Policy": "default-src 'none'; script-src 'self'; style-src 'self'; "
            "img-src 'self' data:; connect-src 'self'; font-src 'self'; "
            "base-uri 'none'; form-action 'self'; frame-ancestors 'none'",
            "Cache-Control": "no-store",
            "X-Frame-Options": "DENY",
            "X-Content-Type-Options": "nosniff",
            "Referrer-Policy": "no-referrer",
            "Permissions-Policy": "camera=(), microphone=(), geolocation=()",
        }
    )
    if private():
        response.headers["Strict-Transport-Security"] = "max-age=31536000"
    return response


@app.post("/login")
async def login(req: Request):
    same_origin(req)
    count_attempt(req)
    if req.headers.get("content-type", "").split(";")[0] != "application/json":
        raise HTTPException(415, "请求格式错误")
    body = bytearray()
    async for part in req.stream():
        if len(body) + len(part) > 1500:
            raise HTTPException(413, "请求过长")
        body.extend(part)
    try:
        supplied = json.loads(body)["password"]
    except (KeyError, TypeError, ValueError):
        raise HTTPException(400, "请求格式错误") from None
    if not isinstance(supplied, str) or not hmac.compare_digest(supplied.encode(), password()):
        raise HTTPException(401, "密码不正确")
    msg = f"{int(time.time()) + TTL}.{secrets.token_urlsafe(24)}"
    r = Response(status_code=204)
    r.set_cookie(
        COOKIE,
        msg + "." + signature(msg),
        max_age=TTL,
        secure=private(),
        httponly=True,
        samesite="strict",
        path="/",
    )
    return r


@app.post("/logout")
def logout(req: Request):
    same_origin(req)
    r = Response(status_code=204)
    r.delete_cookie(COOKIE, secure=private(), httponly=True, samesite="strict", path="/")
    return r


@app.get("/")
def index(req: Request):
    return FileResponse(STATIC / ("index.html" if authenticated(req) else "login.html"))


@app.get("/assets/{name}")
def assets(name: str):
    if name not in ("dashboard.js", "login.js", "style.css", "lab.svg"):
        raise HTTPException(404)
    return FileResponse(STATIC / name)


@contextmanager
def database():
    url = os.getenv("DASHBOARD_DATABASE_URL")
    if not url:
        raise HTTPException(503, "未配置只读数据库")
    with connect(url, True) as c:
        with c.transaction(), c.cursor(row_factory=dict_row) as cur:
            cur.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
            role = cur.execute(
                "SELECT current_user AS name, has_table_privilege('sim.viewdata','INSERT') AS w"
            ).fetchone()
            if role["name"] != READ_ROLE or role["w"]:
                raise HTTPException(503, "数据库权限不符合要求")
            yield cur


@app.get("/healthz")
def health():
    password()
    with database() as cur:
        cur.execute("SELECT 1 FROM sim.viewdata LIMIT 1")
    return {"ok": True}


@app.get("/api/overview")
def overview():
    run = run_id()
    now = int(time.time())
    with database() as c:
        v = {
            r["tag"]: r
            for r in c.execute("SELECT tag,payload,updated FROM sim.viewdata WHERE run=%s", (run,))
        }
        data = {k: r["payload"] for k, r in v.items()}
        status = data.get("status", {})
        seen = v.get("status", {}).get("updated", 0)
        data["health"] = dict(
            now=now,
            heartbeat=seen,
            alive=now - seen < 60,
            fresh=now - status.get("observed", 0) < 45
            and status.get("fresh", False)
            and now - data.get("live", {}).get("ts", 0) < 45,
        )
        data["alerts"] = c.execute(
            """SELECT code,opened,closed,severity,detail FROM sim.alerts
                    WHERE run=%s ORDER BY (closed IS NULL) DESC,opened DESC LIMIT 50""",
            (run,),
        ).fetchall()
        data["delivery"] = c.execute(
            """SELECT * FROM sim.delivery
                      WHERE run=%s""",
            (run,),
        ).fetchone()
        for kind in ("report", "decision", "monthly"):
            r = c.execute(
                """SELECT slot,payload FROM sim.history WHERE run=%s AND kind=%s
                        ORDER BY slot DESC LIMIT 1""",
                (run, kind),
            ).fetchone()
            data[kind] = dict(time=r["slot"], **r["payload"]) if r else None
        data["daily"] = c.execute(
            """SELECT slot,payload FROM sim.history WHERE run=%s AND kind='daily'
                        ORDER BY slot DESC LIMIT 367""",
            (run,),
        ).fetchall()[::-1]
        data["hours"] = c.execute(
            """SELECT slot,payload FROM sim.history WHERE run=%s AND kind='hour'
                       ORDER BY slot DESC LIMIT 24""",
            (run,),
        ).fetchall()[::-1]
        data["windows"] = c.execute(
            """SELECT slot,payload,created FROM sim.history WHERE run=%s
                   AND kind='summary' ORDER BY slot DESC LIMIT 14""",
            (run,),
        ).fetchall()
    return data


@app.get("/api/nav")
def nav_history():
    """End-of-interval NAV, independent of overview and risk lookback limits."""
    run = run_id()
    with database() as c:
        row = c.execute(
            "SELECT payload FROM sim.viewdata WHERE run=%s AND tag='status'", (run,)
        ).fetchone()
        status = row["payload"] if row else {}
        start = status.get("start", 0)
        end = status.get("last", 0)
        result = dict(run=run, start=start, initial=BANK, hours=[], days=[])
        if not start or end <= start:
            return result
        # The worker posts slot = beginning of the closed interval. Never turn
        # live marks into historical closes. Return NAV alone, not full risk data.
        for kind, width, since, field in (
            ("daily", DAY, start, "days"),
            ("hour", HOUR, max(start, end - 31 * DAY), "hours"),
        ):
            rows = c.execute(
                """SELECT slot, (SELECT jsonb_object_agg(key, value->'nav')
                          FROM jsonb_each(h.payload) WHERE key = ANY(%s)) AS nav
                   FROM sim.history h
                   WHERE run=%s AND kind=%s AND slot BETWEEN %s AND %s ORDER BY slot""",
                (list(BOOKS), run, kind, since, end - width),
            )
            for r in rows:
                result[field].append(dict(t=r["slot"] + width, **(r["nav"] or {})))
    return result


@app.get("/api/book/{name}")
def details(name: str):
    if name not in BOOKS:
        raise HTTPException(404)
    run = run_id()
    with database() as c:
        orders_ = c.execute(
            """SELECT slot,kind,payload->%s::text AS rows,created FROM sim.history
             WHERE run=%s AND kind IN ('intent','fills') ORDER BY slot DESC,kind LIMIT 28""",
            (name, run),
        ).fetchall()
        tx = c.execute(
            """SELECT ts,kind,symbol,cashflow,price,units,fee,rate FROM sim.transactions
             WHERE run=%s AND account=%s ORDER BY ts DESC,kind,symbol LIMIT 120""",
            (run, name),
        ).fetchall()
        exposure = c.execute(
            """SELECT symbol,sum((cashflow::text)::double precision) AS flows,
                  sum((cashflow::text)::double precision) FILTER(WHERE kind='fund') AS funding
                  FROM sim.transactions WHERE run=%s AND account=%s GROUP BY symbol""",
            (run, name),
        ).fetchall()
    return dict(orders=orders_, tx=tx, exposure=exposure)


@app.get("/api/alpha")
def alpha_rows():
    with database() as c:
        return c.execute(
            """SELECT payload FROM sim.history WHERE run=%s AND kind='alpha'
                       ORDER BY slot DESC,tag LIMIT 1080""",
            (run_id(),),
        ).fetchall()[::-1]
