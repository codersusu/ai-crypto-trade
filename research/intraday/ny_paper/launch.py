"""Single-replica NY8 service. Require the mounted original ledger to trade on paper."""

import asyncio
import hmac
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import uvicorn
from starlette.concurrency import run_in_threadpool
from starlette.responses import JSONResponse, Response

from foundation import now, require
from handover import LIMIT, install
from observer_health import inspect_state
from service import resume_source, sample_quotes
from web import create_app


def supervise(home, ready, feed):
    if not home.exists():
        while not ready.is_set() and not feed["ready"]:
            try:
                check = sample_quotes(6, ["BTCUSDT", "ZECUSDT"])
                success = all(
                    x["sequences"] and x["mark_count"] and x["stale"] < x["probes"]
                    for x in check["stats"].values()
                )
                print("NY8 public feed", check["stats"], flush=True)
                feed.update(ready=bool(success), checked=now())
            except Exception as error:
                print(
                    "NY8 feed probe failed",
                    type(error).__name__,
                    str(error)[:160],
                    flush=True,
                )
            if not feed["ready"]:
                ready.wait(30)
        ready.wait()
    env = {
        k: os.environ[k]
        for k in ("PATH", "LANG", "TZ", "PYTHONDONTWRITEBYTECODE")
        if k in os.environ
    }
    env["NY8_HOME"] = str(home)
    while True:
        try:
            resume_source(home)
            print("NY8 resuming from mounted ledger", flush=True)
            code = subprocess.call(
                [sys.executable, "-u", "service.py", "resume"], env=env
            )
            print("NY8 worker exited", code, flush=True)
        except Exception as error:
            print("NY8 cannot resume", type(error).__name__, flush=True)
        time.sleep(20)


def application(home, password, ready, feed, secret="", until=0, pinned=""):
    app = create_app(home, password=password)
    lock = asyncio.Lock()

    async def observe(request):
        report = await run_in_threadpool(inspect_state, home)
        if not home.exists():
            report.update(feed_ready=feed["ready"])
        return JSONResponse(report, headers={"Cache-Control": "no-store"})

    async def receive(request):
        if (
            home.exists()
            or now() >= until
            or not hmac.compare_digest(
                request.headers.get("authorization", "").encode("latin-1"),
                ("Bearer " + secret).encode(),
            )
        ):
            return Response(status_code=404)
        if not feed["ready"] or now() - feed["checked"] > 3600000:
            return Response(status_code=503)
        async with lock:
            if home.exists() or now() >= until:
                return Response(status_code=404)
            length = request.headers.get("content-length", "")
            if not length.isdecimal() or not 0 < int(length) <= LIMIT:
                return Response(status_code=413)
            data = bytearray()
            async for chunk in request.stream():
                if len(data) + len(chunk) > LIMIT:
                    return Response(status_code=413)
                data.extend(chunk)
            if now() >= until or len(data) != int(length):
                return Response(status_code=400)
            try:
                # A disconnect after upload must not strand an installed ledger.
                receipt = await run_in_threadpool(install, home, bytes(data), pinned)
            except Exception as ex:
                print("NY8 refused handover", type(ex).__name__, flush=True)
                return Response(status_code=422)
            ready.set()
            return JSONResponse(receipt, headers={"Cache-Control": "no-store"})

    app.add_route("/health/observer", observe, methods=["GET"])
    if not home.exists() and len(secret) >= 32 and len(pinned) == 64 and now() < until:
        app.add_route("/bootstrap", receive, methods=["POST"])
    return app


def main():
    home = Path(os.environ["NY8_HOME"]).resolve()
    mount = Path(os.environ["RAILWAY_VOLUME_MOUNT_PATH"]).resolve()
    require(
        home.parent == mount and mount.is_dir() and home.name == "ny8", "missing volume"
    )
    ready = threading.Event()
    feed = {"ready": False}
    app = application(
        home,
        os.environ["NY8_READ_PASSWORD"],
        ready,
        feed,
        os.environ.get("NY8_HANDOVER_KEY", ""),
        int(os.environ.get("NY8_HANDOVER_UNTIL", "0")),
        os.environ.get("NY8_ENTRY_SHA", ""),
    )
    threading.Thread(target=supervise, args=(home, ready, feed), daemon=True).start()
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=int(os.environ.get("PORT", "8080")),
        access_log=False,
        server_header=False,
        proxy_headers=False,
        ws="none",
    )


if __name__ == "__main__":
    main()
