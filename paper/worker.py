"""Always-on service. In-process timers are idempotent and safe across restarts."""

import asyncio
import logging
import os
import signal
import time

import httpx
import psycopg

from . import BOOKS, DAY, HOUR, VERSION, bookfill
from .db import Store, connect
from .engine import SETTLE_LAG, Engine, account_cards, held, initial, requested
from .execution import SOCKET_ERRORS, probe
from .ledger import Incomplete
from .market import MarkStream, Public, active, daily, seed
from .monitor import cohort, liquidity, report, risk_checks, sample_depth
from .notify import deliver, heartbeat_url, ping, telegram

LOG = logging.getLogger("paper")
HEALTH = {"beat": 0.0, "mode": "starting"}


def log_error(source, exc):
    # No URLs, HTTP response bodies, SQL query strings or variables in logs.
    safe = str(exc)[:96] if type(exc) is Incomplete else ""
    LOG.warning("%s %s %s", source, type(exc).__name__, safe)


async def health(reader, writer):
    try:
        line = await asyncio.wait_for(reader.readline(), 3)
        ok = (
            line.startswith(b"GET /healthz ")
            and HEALTH["beat"] > time.monotonic() - 90
            and HEALTH["mode"] in ("leader", "standby")
        )
        status = b"200 OK" if ok else b"503 Service Unavailable"
        writer.write(
            b"HTTP/1.1 " + status + b"\r\nCache-Control: no-store\r\nConnection: close\r\n"
            b"Content-Length: 2\r\n\r\n" + (b"ok" if ok else b"no")
        )
        await writer.drain()
    except (TimeoutError, ConnectionError, ValueError):
        pass
    finally:
        writer.close()


def heartbeat(db, engine, marks, mode, now, counts, posted, pinged, stream=None):
    s = engine.state
    z = engine.market
    valid = set(marks) >= (held(s) | requested(s) | {"BTCUSDT"})
    stamp = min(
        (marks[k]["ts"] for k in (held(s) | requested(s) | {"BTCUSDT"}) if k in marks),
        default=0.0,
    )
    fresh = valid and -5 <= now - stamp <= 30
    delay = max(0, int(now - (s["next"] or now)))
    cards = account_cards(s, {k: r["price"] for k, r in marks.items()}) if fresh else None
    status = dict(
        run=db.run,
        version=VERSION,
        f_depth_from=bookfill.START,
        depth_from=bookfill.START,
        paired_since=s.get("shadow", {}).get("start"),
        created=s["created"],
        start=s["start"],
        next=s["next"],
        last=s["last_ts"],
        settled=s["cycles"],
        gaps=s["gaps"],
        phase=mode,
        server=int(now),
        observed=int(stamp),
        fresh=fresh,
        delay=delay,
        complete=z["asof"],
        eligible=z["recent"][-1]["eligible"],
        count=counts,
        journal=s["checked"],
        posted=posted,
        checked=s["last_check"],
        rate_checked=s.get("rate_checked"),
        late_rates=s.get("late_rates", 0),
        funding_change=s.get("funding_change"),
        telegram=bool(telegram()),
        watchdog=bool(heartbeat_url()),
        pinged=pinged,
        shadow="public",
        stream=stream,
        books={k: {"code": c, "title": l, "cap": cap} for k, (c, l, cap) in BOOKS.items()},
    )
    with db.atomic():
        db.show("status", status, now)
        if cards:
            db.show("live", dict(ts=int(stamp), cards=cards), now)
        if mode not in ("warming", "starting"):
            db.issue("stale", not fresh, "持仓或基准标记价超过 30 秒，估值待核", now)
            db.issue("delay", delay > 300, "整点账本检查延迟超过五分钟", now)
            if cards:
                risk_checks(db, cards, now)
    return fresh and delay < 180 and mode in ("ready", "running")


class Runner:
    """Independent loops for prices, accounting, diagnostics and alert delivery."""

    def __init__(self, db, api):
        start = int(time.time())
        password = os.getenv("DB_READER_PASSWORD", "")
        if len(password) < 28 or not password.isascii():
            raise ValueError("Use a strong DB_READER_PASSWORD")
        self.db = db
        self.api = api
        try:
            s, market = db.setup(initial(start), start, password)
            frozen = seed()
            self.posted = db.verify(s)
            s["last_check"] = start
            s["checked"] = self.posted
            with db.atomic():
                db.save(s)
        except psycopg.Error:
            raise
        except Exception as exc:
            with db.atomic():
                db.issue(
                    "journal",
                    True,
                    "启动核验失败，已禁止启动。请检查预热文件、账本和检查点",
                    start,
                )
            raise Incomplete("Startup verification failed") from exc
        self.engine = Engine(db, api, s, market or frozen["state"])
        self.reference = frozen["alpha"]
        self.mode = "starting"
        self.rules = {}
        self.prices = {}
        self.stream = MarkStream()
        self.ws_missing = None
        self.synced = 0.0
        self.pinged = 0
        self.progress = False
        self.good = True
        self.count = 0
        self.ready = asyncio.Event()
        with db.atomic():
            db.issue("journal", False, "启动与账本核验", start)
            db.show(
                "reference",
                dict(first=frozen["first"], last=frozen["last"], series=self.reference),
                start,
            )
            if telegram():
                db.notify("telegram-check", "通知通道已连接 · 仅模拟，禁止实盘", start)

    def issue(self, key, alarm, message, level="red"):
        with self.db.atomic():
            self.db.issue(key, alarm, message, self.api.now(), level)

    async def ticker(self):
        while True:
            try:
                now = time.time()
                if now - self.api.last_sync > 300:
                    await self.api.sync()
                if now - self.synced >= 300:
                    self.rules = await self.api.catalog()
                    self.count = len(active(self.rules, self.api.now()))
                    self.synced = time.time()
                self.prices = await self.api.prices(self.rules)
                self.good = True
                self.ready.set()
            except (Incomplete, KeyError, ValueError) as ex:
                log_error("primary", ex)
                self.good = False
            now = self.api.now()
            if now - self.engine.state["created"] > 90 or self.ready.is_set():
                self.issue("feed", not self.good, "公开行情或时钟检查", "orange")
            valuation, status = self.stream.merge(self.prices, self.symbols(), now)
            if status["expected"] != status["recent"]:
                self.ws_missing = self.ws_missing or now
                if now - self.ws_missing >= 60:
                    self.issue("stream", True, "秒级标记价流覆盖不足，使用 REST 补充", "orange")
            else:
                self.ws_missing = None
                self.issue("stream", False, "秒级标记价流覆盖", "orange")
            self.progress = heartbeat(
                self.db,
                self.engine,
                valuation,
                self.mode,
                now,
                self.count,
                self.posted,
                self.pinged,
                status,
            )
            HEALTH.update(beat=time.monotonic(), mode="leader")
            await asyncio.sleep(10)

    def symbols(self):
        s = self.engine.state
        return held(s) | requested(s) | {"BTCUSDT"}

    async def streaming(self):
        await self.ready.wait()
        await self.stream.watch(self.symbols, self.api.now)

    async def fast_risk(self):
        # New marks can trigger an alert between regular snapshots. Do not book fills
        # or change position sizes using these observations.
        await self.ready.wait()
        previous = {}
        while True:
            now = self.api.now()
            keys = self.symbols()
            s = self.engine.state
            prices, _ = self.stream.merge(self.prices, keys, now)
            if all(k in prices and -5 <= now - prices[k]["ts"] <= 30 for k in keys):
                for name, b in s["books"].items():
                    shorts = {k for k, u in b["qty"].items() if u < 0}
                    shorts.update(
                        o["symbol"]
                        for o in s["pending"].get(name, [])
                        if o["side"] == "add" and o["delta"] < 0
                    )
                    shocks = []
                    for k in shorts:
                        ref = s["closed"].get(k) or s["work"].get("opens", {}).get(k)
                        threshold = 1.15 if previous.get(name) else 1.20
                        if ref and prices[k]["price"] >= threshold * ref:
                            shocks.append(k)
                    active_ = bool(shocks)
                    if previous.get(name) != active_:
                        note = f"{BOOKS[name][0]} · 空头相对最近整点或开盘上涨 20%"
                        if shocks:
                            note += " · " + ", ".join(sorted(shocks)[:4])
                        self.issue("fast-short-" + name, active_, note)
                        previous[name] = active_
            await asyncio.sleep(1)

    async def accounting(self):
        await self.ready.wait()
        needs_warm = True
        while True:
            s = self.engine.state
            now = self.api.now()
            try:
                if not self.good or time.time() - self.api.last_sync > 360:
                    raise Incomplete("Clock/catalog not synchronized")
                if needs_warm:
                    self.mode = "warming"
                    await self.engine.warm(self.rules)
                    needs_warm = False
                    s = self.engine.state
                    LOG.info("Market ready. Six books armed. UTC start %d", s["start"])
                if now >= s["next"] + SETTLE_LAG:
                    self.mode = "reconciling"
                    rules = self.rules
                    if s["next"] % DAY <= 2 * HOUR:
                        rules = await self.api.catalog()
                        self.rules = rules
                        self.synced = time.time()
                    if await self.engine.step(rules, self.prices):
                        self.posted = self.db.journal_size()
                        LOG.info("UTC hour %d committed", self.engine.state["last_ts"])
                self.mode = "ready" if self.api.now() < s["start"] else "running"
                self.issue("engine", False, "行情、结算与账本核验")
            except (Incomplete, KeyError, ValueError) as ex:
                log_error("accounting", ex)
                self.mode = "paused"
                self.issue("engine", True, "行情、结算或账本未通过核验，已暂停推进")
                await asyncio.sleep(12)
                continue
            await asyncio.sleep(1 if self.api.now() >= self.engine.state["next"] else 5)

    async def diagnostics(self):
        await self.ready.wait()
        while True:
            s = self.engine.state
            now = self.api.now()
            try:
                if self.good and s["start"] and now >= s["start"]:
                    await sample_depth(self.db, self.api, s)
                    # Label observations can be recovered; trades cannot.
                    if now % DAY > 3 * HOUR + 30 and s["last_ts"] >= daily(now) + 3 * HOUR:
                        origins = self.db.recent(
                            "origin", max(s["start"], daily(now) - 7 * DAY), daily(now)
                        )
                        for day, _, _ in origins:
                            if not self.db.has("entry", day):
                                await cohort(self.db, self.api, self.rules, day, self.reference)
                        self.issue("alpha", False, "Alpha 数据检查")
            except (Incomplete, KeyError, ValueError) as ex:
                log_error("diagnostics", ex)
                self.issue("alpha", True, "Alpha 或盘口数据未齐，独立标为待核", "orange")
            if s["start"] and now >= s["start"] + 3 * HOUR + 600:
                day = daily(now)
                if now - day >= 3 * HOUR + 600:
                    self.issue(
                        "report",
                        s["last_ts"] < day + 3 * HOUR,
                        "日报对账进度",
                        "orange",
                    )
                report(self.db, day, s, now)
            if self.good and s["start"] and s["last_ts"] >= daily(now) + 3 * HOUR:
                try:
                    await liquidity(self.db, self.api, s, daily(now))
                    self.issue("exit-data", False, "退出容量核对", "orange")
                except (Incomplete, KeyError, ValueError) as ex:
                    log_error("exit data", ex)
                    self.issue("exit-data", True, "无法估算最近减仓容量", "orange")
            await asyncio.sleep(15)

    def f_marks(self, keys, now):
        values, _ = self.stream.merge(self.prices, keys, now)
        return {k: dict(ts=values[k]["ts"], price=values[k]["price"]) for k in keys if k in values}

    async def execution_checks(self):
        await self.ready.wait()
        while True:
            if self.good:
                try:
                    await probe(self.db, self.api, self.engine.state, self.f_marks)
                except SOCKET_ERRORS as ex:
                    # Missing evidence remains in the denominator of the daily report.
                    log_error("order-book probe", ex)
            await asyncio.sleep(2)

    async def messaging(self):
        last = 0
        async with httpx.AsyncClient(timeout=8, follow_redirects=False) as http:
            while True:
                now = time.time()
                await deliver(self.db, http, now)
                if heartbeat_url() and self.progress and recent_leader() and now - last >= 60:
                    if await ping(http):
                        self.pinged = int(now)
                    last = now
                await asyncio.sleep(4)

    async def run(self):
        async with asyncio.TaskGroup() as group:
            for fn in (
                self.ticker,
                self.accounting,
                self.diagnostics,
                self.execution_checks,
                self.messaging,
                self.streaming,
                self.fast_risk,
            ):
                group.create_task(fn())


def recent_leader():
    # A running message sender alone must never keep the external watchdog green.
    return HEALTH["mode"] == "leader" and time.monotonic() - HEALTH["beat"] < 45


async def run_worker(db, api):
    try:
        runner = Runner(db, api)
    except Incomplete:
        # The normal delivery loop has not started yet. Drain one message under
        # the same writer lease, respecting the existing FIFO and retry time.
        HEALTH.update(mode="error")
        if telegram():
            async with httpx.AsyncClient(timeout=8, follow_redirects=False) as http:
                await deliver(db, http, time.time())
        raise
    await runner.run()


async def serve():
    while True:
        api = Public()
        try:
            with connect(os.environ["DATABASE_URL"]) as connection:
                db = Store(connection)
                while not db.elect():
                    HEALTH.update(mode="standby", beat=time.monotonic())
                    await asyncio.sleep(4)
                LOG.info("Writer lease acquired")
                await run_worker(db, api)
        except (psycopg.Error, Incomplete, ExceptionGroup) as e:
            for ex in getattr(e, "exceptions", [e]):
                log_error("worker-restart", ex)
            HEALTH.update(mode="error")
            await asyncio.sleep(10)
        finally:
            await api.close()


async def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    port = int(os.getenv("PORT", "8080"))
    server = await asyncio.start_server(health, os.getenv("HOST", "0.0.0.0"), port)
    task = asyncio.create_task(serve())
    for sig in (signal.SIGTERM, signal.SIGINT):
        asyncio.get_running_loop().add_signal_handler(sig, task.cancel)
    async with server:
        try:
            await task
        except asyncio.CancelledError:
            LOG.info("Releasing writer lease")


if __name__ == "__main__":
    asyncio.run(main())
