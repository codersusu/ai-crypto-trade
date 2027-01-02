"""Only point TEST_DATABASE_URL at a dedicated, disposable PostgreSQL database."""

import asyncio
import json
import os
import secrets

import httpx
import psycopg
import pytest
from fastapi.testclient import TestClient

from paper import BANK, BOOKS, DAY, HOUR, worker
from paper.db import Store, connect
from paper.engine import OPEN_GRACE, Engine, account_cards, initial
from paper.ledger import Incomplete
from paper.market import Public, seed
from paper.monitor import cohort, report, sample_depth
from paper.notify import deliver
from paper.web import app, attempts

pytestmark = pytest.mark.skipif(
    not os.getenv("TEST_DATABASE_URL"), reason="no dedicated test database"
)


class Clock:
    many = Public.many

    def __init__(self):
        st = seed()["state"]
        self.start = st["asof"] + DAY
        self.clock = self.start + 25
        self.market = st
        self.rules = {
            k: dict(
                id=a["id"],
                end=4_000_000_000,
                status="TRADING",
                step=0.000001,
                max=1e10,
                min=5.0,
                min_qty=0.000001,
            )
            for k, a in st["market"].items()
        }
        self.px = {k: a["c"][-1] for k, a in st["market"].items()}
        self.missing = False

    def now(self):
        return self.clock

    async def prices(self, rules):
        return {
            k: dict(ts=self.clock, price=p, next=(self.clock // (8 * HOUR) + 1) * 8 * HOUR)
            for k, p in self.px.items()
        }

    async def rates(self, start, end, allowed):
        return {
            (k, start): dict(symbol=k, t=start, ms=1000 * start + 2, rate=0.0001, price=self.px[k])
            for k in allowed
            if not self.missing and start % (8 * HOUR) == 0
        }

    async def opens(self, keys, t):
        return {k: self.px[k] for k in keys}

    async def ranges(self, keys, t):
        return {
            k: dict(low=self.px[k] * 0.99, high=self.px[k] * 1.01, close=self.px[k]) for k in keys
        }

    async def candles(self, keys, t):
        assert self.clock >= t + HOUR
        return {k: dict(price=self.px[k], size=1e13) for k in keys}

    async def depth(self, k):
        return dict(
            asks=[[self.px[k] * 1.001, 1e9]],
            bids=[[self.px[k] * 0.999, 1e9]],
            seq=self.clock,
            exchange=self.clock * 1000 - 1,
            received=self.clock * 1000,
        )

    async def bars(self, k, t, n, width=HOUR):
        assert self.clock >= t + n * width
        p = self.px[k]
        return [dict(vwap=p, close=p, quote=1e8, buy=5e7) for _ in range(n)]


@pytest.fixture
def runner(monkeypatch):
    cfg = os.environ["TEST_DATABASE_URL"]
    # The role is cluster-wide. Use only a dedicated test cluster or existing test password.
    pwd = os.environ.get("TEST_READER_PASSWORD") or secrets.token_urlsafe(34)
    monkeypatch.setenv("DB_READER_PASSWORD", pwd)
    api = Clock()
    run = "test-" + secrets.token_hex(6)
    monkeypatch.setenv("PAPER_RUN", run)
    monkeypatch.setenv("DASHBOARD_PASSWORD", secrets.token_urlsafe(30))
    monkeypatch.setenv("DASHBOARD_ORIGIN", "https://testserver")
    monkeypatch.setenv(
        "DASHBOARD_DATABASE_URL",
        psycopg.conninfo.make_conninfo(cfg, user="paper_dashboard", password=pwd),
    )
    with connect(cfg) as c:
        db = Store(c)
        assert db.elect()
        s, _ = db.setup(initial(api.clock), api.clock, pwd)
        e = Engine(db, api, s, api.market)
        asyncio.run(e.warm(api.rules))
        yield e


def tick(e, h, lag=30):
    async def step():
        a = e.api
        a.clock = a.start + h * HOUR + lag
        return await e.step(a.rules, await a.prices(a.rules))

    return asyncio.run(step())


def test_complete_days_restore_and_delayed_funding(runner):
    e = runner
    d = e.api.start
    assert tick(e, 0) and tick(e, 1) and tick(e, 2)
    assert e.db.has("intent", d + 2 * HOUR)
    assert not e.db.has("fills", d + 2 * HOUR)
    assert not tick(e, 2, 56)
    for lag in (240, 960, 1860, 2760):
        e.api.clock = d + 2 * HOUR + lag
        for _ in range(2):
            asyncio.run(sample_depth(e.db, e.api, e.state))
    assert len(e.db.recent("depth")) == 4
    s, m = e.db.load()
    e = Engine(e.db, e.api, s, m)
    assert tick(e, 3)
    assert e.state["cycles"] == 1 and all(b["trades"] > 0 for b in e.state["books"].values())
    n = e.db.verify(e.state)
    assert n > 0
    assert not tick(e, 3)
    assert n == e.db.verify(e.state)
    for h in range(4, 8):
        tick(e, h)
    e.api.missing = True
    with pytest.raises(Incomplete, match="settled"):
        tick(e, 8)
    assert e.state["next"] == d + 8 * HOUR and e.db.verify(e.state) == n
    e.api.missing = False
    assert tick(e, 8, 150)
    posted = e.db.journal_size()
    assert posted == e.db.verify(e.state) > n
    worker.heartbeat(
        e.db,
        e,
        asyncio.run(e.api.prices(e.api.rules)),
        "running",
        e.api.now(),
        len(e.api.rules),
        posted,
        0,
    )
    status = e.db.view("status")
    assert status["posted"] == posted and status["journal"] == n
    assert not tick(e, 8, 200)
    ref = seed()["alpha"]
    asyncio.run(cohort(e.db, e.api, e.api.rules, d, ref))
    report(e.db, d, e.state, e.api.now())
    assert len(e.db.recent("report")) == 1
    assert not e.db.recent("alpha")
    for h in range(9, 28):
        assert tick(e, h)
    asyncio.run(cohort(e.db, e.api, e.api.rules, d + DAY, ref))
    assert len(e.db.recent("alpha")) == 3
    assert e.db.verify(e.state) == e.state["checked"]
    assert e.db.recent("daily")[0][2]["C_base"]["nav"] < BANK
    assert all(r["h"] == 1 for _, _, r in e.db.recent("alpha"))
    saved, _ = e.db.load()
    assert saved == e.state
    saved["books"]["C_base"]["cash"] += 1
    with pytest.raises(Incomplete):
        e.db.verify(saved)


def test_late_cut_blocks_add_without_retroactive_fill(runner):
    e = runner
    tick(e, 0)
    tick(e, 1, OPEN_GRACE + 1)
    tick(e, 2)
    tick(e, 3)
    assert e.state["gaps"] == 2
    assert not e.db.recent("intent") and not e.db.recent("fills")
    assert e.state["cycles"] == 0 and e.db.verify(e.state) == 0


def test_pg_lock_atomicity_alert_edges(runner):
    e = runner
    db = e.db
    with connect(os.environ["TEST_DATABASE_URL"]) as c:
        assert not Store(c).elect()
    with pytest.raises(psycopg.errors.UniqueViolation):
        with db.atomic():
            db.add("summary", 111, {})
            db.add("summary", 111, {})
    assert not db.has("summary", 111)
    for i, shown in enumerate((True, True, False, False)):
        with db.atomic():
            db.issue("stage", shown, "中断", e.api.start + i)
    pending = [r for r in db.pending(e.api.start + 5) if "中断" in r[2]]
    assert len(pending) == 2 and "恢复" in pending[1][2]


def test_auth_stale_and_readonly(runner):
    e = runner
    tick(e, 0)
    for h in (1, 2, 3):
        tick(e, h)
    with e.db.atomic():
        e.db.show("status", dict(observed=2, fresh=True), 2)
        e.db.show("live", dict(cards=account_cards(e.state, e.api.px), ts=2), 2)
    with connect(os.environ["DASHBOARD_DATABASE_URL"], True) as c:
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            c.execute("SELECT state FROM sim.runs LIMIT 1")
        with pytest.raises(psycopg.errors.ReadOnlySqlTransaction):
            c.execute("UPDATE sim.viewdata SET updated=updated")
    attempts.clear()
    headers = {"origin": "https://testserver"}
    with TestClient(app, base_url="https://testserver") as client:
        assert client.get("/healthz").json() == {"ok": True}
        assert client.get("/api/overview").status_code == 401
        assert client.get("/api/book/C_base").status_code == 401
        assert client.post("/login", json={"password": "bad"}).status_code == 403
        assert client.post("/login", headers=headers, json={"password": "bad"}).status_code == 401
        auth = client.post(
            "/login",
            headers=headers,
            json={"password": os.environ["DASHBOARD_PASSWORD"]},
        )
        assert auth.status_code == 204
        assert all(
            v in auth.headers["set-cookie"].lower()
            for v in ("secure", "httponly", "samesite=strict")
        )
        v = client.get("/api/overview")
        assert v.status_code == 200 and v.headers["cache-control"] == "no-store"
        assert not v.json()["health"]["alive"] and not v.json()["health"]["fresh"]
        for n in BOOKS:
            z = client.get("/api/book/" + n)
            assert z.status_code == 200 and len(z.json()["tx"]) > 0
        assert client.get("/api/book/L_base").status_code == 404
        assert client.get("/api/alpha").status_code == 200
        assert client.post("/logout", headers=headers).status_code == 204
        assert client.get("/api/overview").status_code == 401


def test_telegram_retry_without_network(runner, monkeypatch):
    e = runner
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "123456:" + "T" * 35)
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "123456")
    calls = []

    def mock(req):
        calls.append(json.loads(req.content)["text"])
        assert req.url.host == "api.telegram.org" and req.method == "POST"
        if len(calls) == 1:
            return httpx.Response(429, json={"parameters": {"retry_after": 60}})
        return httpx.Response(200, json={"ok": True})

    async def send():
        async with httpx.AsyncClient(transport=httpx.MockTransport(mock)) as http:
            for delta in [0, 20, 61, 62]:
                await deliver(e.db, http, e.api.clock + delta)

    asyncio.run(send())
    assert len(calls) == 2 and calls[0] == calls[1]
    assert not e.db.pending(e.api.clock + 100)


def test_late_payment_uses_original_inventory_and_corrections_pause(runner, monkeypatch):
    e = runner
    for hour in range(4):
        assert tick(e, hour)
    db, api = e.db, e.api
    stamp = api.start + 3 * HOUR
    name = "C_base"
    b = e.state["books"][name]
    key = sorted(b["qty"])[0]
    opening = b["qty"][key]
    initial_funding = b["funding"]
    original = api.rates
    late = dict(symbol=key, t=stamp, ms=stamp * 1000, rate=0.005, price=api.px[key])
    changed = False

    async def revised(start, end, allowed):
        result = await original(start, end, allowed)
        if start == stamp and key in allowed:
            result[key, start] = late
        if changed and key in allowed and (key, start) in result:
            result[key, start].update(rate=0.009)
        return result

    monkeypatch.setattr(api, "rates", revised)
    assert tick(e, 4)
    assert e.state["late_rates"] == 1 and e.state["rate_checked"] == stamp
    assert e.state["books"][name]["funding"] == pytest.approx(
        initial_funding - opening * late["rate"] * late["price"]
    )
    assert db.recent("hour_input", stamp, stamp)[0][2]["late"] == [late]
    assert not tick(e, 4)
    s, st = db.load()
    e = Engine(db, api, s, st)
    for hour in range(5, 9):
        assert tick(e, hour)
    n = db.verify(e.state)
    changed = True
    with pytest.raises(Incomplete, match="Funding history changed"):
        tick(e, 9)
    assert e.state["last_ts"] == stamp + 5 * HOUR and db.verify(e.state) == n
    assert not db.has("hour_input", stamp + 5 * HOUR)
    changed = False
    assert tick(e, 9, 130)
    assert e.state["late_rates"] == 1 and db.verify(e.state) == n


def test_outbox_respects_chat_backoff_and_expiration(runner):
    db = runner.db
    start = runner.api.clock
    first = db.pending(start)[0]
    with db.atomic():
        db.delivery(first[0], False, start, 70)
        db.notify("alert", "告警", start + 1)
        db.notify("resolved", "已恢复", start + 2)
    assert db.pending(start + 65) == []
    queue = db.pending(start + 70)
    assert [r[2] for r in queue] == [first[2], "告警", "已恢复"]
    with db.atomic():
        db.delivery(first[0], True, start + 70, 0)
    assert [r[2] for r in db.pending(start + 71)] == ["告警", "已恢复"]
    assert db.pending(start + 2 * DAY + 5) == []


def test_lot_probe_duplicates_do_not_inflate_report(runner, monkeypatch):
    from paper.execution import Capture, probe

    e = runner
    d = e.api.start
    for i in [0, 1, 2]:
        assert tick(e, i)
    calls = []

    async def sample(self, at):
        calls.append(at)
        result = {}
        for k in self.books:
            p = e.api.px[k]

            def sample_at(ts, p=p):
                return dict(
                    bids=[[p * 0.999, 1e9]],
                    asks=[[p * 1.001, 1e9]],
                    seq=9,
                    exchange=ts - 100,
                    received=ts,
                    anchor=8,
                    gaps=0,
                    observed=ts,
                )

            result[k] = dict(arrival=sample_at(at), active=sample_at(at + 500), trades=[])
        return result

    monkeypatch.setattr(Capture, "observe", sample)
    for lag in (240, 960, 1860, 2760):
        e.api.clock = d + 2 * HOUR + lag - 20
        asyncio.run(probe(e.db, e.api, e.state))
        asyncio.run(probe(e.db, e.api, e.state))
    assert len(calls) == len(set(calls)) == 4
    assert len(e.db.recent("probe_inputs")) == 4
    assert tick(e, 3, 601)
    report(e.db, d, e.state, e.api.now())
    result = e.db.recent("report")[0][2]["execution"]
    for row in result.values():
        p = row["probe"]
        assert p["count"] == p["seen"] and p["seen"] >= row["submitted"]
        assert p["coverage"] == pytest.approx(1)
        assert p["ratio"] == pytest.approx(1)
        assert p["lower"] == 0 and p["timeout"] == p["passive_seen"] - p["passive_min"]
        assert p["p95"] == pytest.approx(10)
    assert e.db.verify(e.state) == e.state["checked"]


def test_data_gap_does_not_clear_active_weakness(runner):
    e = runner
    d = e.api.start
    tick(e, 0)
    with e.db.atomic():
        e.db.add("origin", d - 31 * DAY, {})
        e.db.issue("watch-C", True, "弱势", d - 2 * DAY, "orange")
    e.api.clock = d + 3 * HOUR + 300
    asyncio.run(cohort(e.db, e.api, e.api.rules, d, seed()["alpha"]))
    codes = {
        r[0]
        for r in e.db.conn.execute(
            "SELECT code FROM sim.alerts WHERE run=%s AND closed IS NULL", (e.db.run,)
        )
    }
    assert {"watch-C", "coverage-C"} <= codes


def test_carry_requires_full_days_and_complete_execution(runner):
    from paper.alpha import carrying_costs

    e = runner
    d = e.api.start
    rows = [
        (
            d + i * DAY,
            "",
            {k: dict(nav=1000, change=0, funding=-1, fees=0.5, terminal=0.1) for k in BOOKS},
        )
        for i in range(30)
    ]
    end = d + 30 * DAY
    assert not carrying_costs(rows, end, False)["C_base"]["ready"]
    assert not carrying_costs(rows[1:], end, True)["C_base"]["ready"]
    assert not carrying_costs(rows[:-1] + [rows[-2]], end, True)["C_base"]["ready"]
    result = carrying_costs(rows, end, True)
    for k in BOOKS:
        v = result[k]
        assert v["ready"] and v["poor"] and v["expensive"]
        assert v["funding"] == pytest.approx(-0.03)
        assert v["costs"] == pytest.approx(0.018)
    with e.db.atomic():
        for ts, _, a in rows:
            e.db.add("daily", ts, a)
            for h in (1, 2):
                e.db.add("summary", ts + h * HOUR, dict(committed=True))
    e.state["last_ts"] = end + 3 * HOUR
    report(e.db, end, e.state, end + 4 * HOUR)
    assert e.db.recent("report")[0][2]["carry"] == result
    codes = {
        r[0]
        for r in e.db.conn.execute(
            "SELECT code FROM sim.alerts WHERE run=%s AND closed IS NULL", (e.db.run,)
        )
    }
    assert {"carry-poor", "carry-expensive"} <= codes


def test_stress_alert_states_shock_and_order_status(runner):
    from paper.monitor import risk_checks

    e = runner
    d = e.api.start
    r = dict(room10=910, single=150, pair=-152.115, broad=270, joint=400)
    card = dict(risk=r, nav=1000, pos={}, awaiting=6)
    with e.db.atomic():
        risk_checks(e.db, {"F_base": card}, d)
        risk_checks(e.db, {"F_base": card}, d + 1)
        risk_checks(e.db, {"F_base": dict(card, risk=dict(r, pair=110), awaiting=0)}, d + 2)
    messages = [row[2] for row in e.db.pending(d + 3) if "压力" in row[2]]
    assert len(messages) == 2
    assert all(x in messages[0] for x in ("假设", "500%", "-152.", "待成交意向", "1000.00"))
    assert all(x in messages[1] for x in ("已恢复", "已成交持仓", "+110.00"))


def test_checkpoint_failure_delivers_before_background_tasks(runner, monkeypatch):
    """The failed boot must still notify, without starting the accounting loop."""
    e, reqs = runner, []
    db = e.db
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "123456:" + "T" * 35)
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "123456")
    monkeypatch.setattr(worker, "HEALTH", dict(mode="standby", beat=0))
    real_client = httpx.AsyncClient

    def accept(req):
        reqs.append(json.loads(req.content)["text"])
        assert req.url.host == "api.telegram.org"
        return httpx.Response(200, json={"ok": True})

    monkeypatch.setattr(
        worker.httpx,
        "AsyncClient",
        lambda **kw: real_client(transport=httpx.MockTransport(accept), **kw),
    )
    with db.atomic():
        db.conn.execute("UPDATE sim.runs SET last_seq=1 WHERE run=%s", (db.run,))
    for _ in range(2):
        with pytest.raises(Incomplete):
            asyncio.run(worker.run_worker(db, e.api))
    assert len(reqs) == 1 and "禁止启动" in reqs[0]
    assert worker.HEALTH["mode"] == "error"
    assert (
        db.conn.execute("SELECT count(*) FROM sim.journal WHERE run=%s", (db.run,)).fetchone()[0]
        == 0
    )
    with db.atomic():
        db.conn.execute("UPDATE sim.runs SET last_seq=0 WHERE run=%s", (db.run,))
    worker.Runner(db, e.api)
    worker.Runner(db, e.api)
    rows = db.conn.execute(
        "SELECT body FROM sim.outbox WHERE run=%s AND dedup LIKE 'clear:journal:%%'",
        (db.run,),
    ).fetchall()
    assert len(rows) == 1 and "已恢复" in rows[0][0]

    async def flush():
        async with httpx.AsyncClient() as http:
            await deliver(db, http, worker.time.time())

    asyncio.run(flush())
    assert len(reqs) == 2 and "已恢复" in reqs[1] and "启动与账本核验" in reqs[1]


def test_paired_settlement_survives_restart_and_one_missing_window(runner, monkeypatch):
    from paper import bookfill
    from paper.bookfill import DEPTH_AT, MODEL, F
    from paper.execution import Capture, probe

    e = runner
    d = e.api.start
    monkeypatch.setattr(bookfill, "START", d)
    api = e.api
    assert tick(e, 0) and tick(e, 1) and tick(e, 2)
    assert e.state["work"]["f_model"] == MODEL
    db = e.db
    decision = db.recent("decision")[0][2]
    assert decision["f_model"] == MODEL and decision["f_raw"]
    assert all(v >= -0.07 for v in decision["targets"][F].values())

    def marks(keys, now):
        return {k: dict(ts=now - 0.2, price=api.px[k]) for k in keys}

    async def observe(self, at):
        assert self.mark_reader
        self.f_marks = dict(at=at, values=self.mark_reader(at / 1000))
        data = {}
        for k in self.books:
            p = api.px[k]

            def snap(ts, p=p):
                return dict(
                    bids=[[p * 0.999, 1e9]],
                    asks=[[p * 1.001, 1e9]],
                    seq=17,
                    anchor=14,
                    exchange=ts - 100,
                    received=ts - 80,
                    observed=ts,
                    gaps=0,
                )

            data[k] = dict(arrival=snap(at), active=snap(at + 500), trades=[])
        return data

    monkeypatch.setattr(Capture, "observe", observe)
    for lag in DEPTH_AT[1:]:
        api.clock = d + 2 * HOUR + lag - 20
        asyncio.run(probe(db, api, e.state, marks))
        asyncio.run(probe(db, api, e.state, marks))
    assert len(db.recent("f_marks")) == len(db.recent("probe_inputs")) == 3
    saved, market = db.load()
    e = Engine(db, api, saved, market)
    assert tick(e, 3, 601)
    report(db, d, e.state, api.now())
    result = db.recent("report")[0][2]["execution"]
    f = result[F]
    assert f["model"] == MODEL and f["slip"] == pytest.approx(10)
    assert 0 < f["unseen"] < f["children"] and f["missed"]["book_gap"] > 0
    assert "hour_limit" not in f["missed"]
    assert f["notional"] + sum(f["missed"].values()) == pytest.approx(f["desired"])
    assert f["paid"] == pytest.approx(e.state["books"][F]["fees"])
    assert all(rec["model"] == MODEL for rec in result.values())
    assert all(rec["missed"]["book_gap"] > 0 for rec in result.values())
    paired = db.view("comparison")
    assert paired["start"] == d and paired["asof"] == d + 3 * HOUR
    assert set(paired["cards"]) == set(BOOKS)
    for k, card in paired["cards"].items():
        assert card["primary"]["ratio"] == pytest.approx(result[k]["ratio"])
        assert card["shadow"]["ratio"] > card["primary"]["ratio"]
        assert card["base"] == BANK
        assert card["primary"]["ret"] != card["shadow"]["ret"]
        for side in ("primary", "shadow"):
            assert card[side]["dd"] == card[side]["mdd"] < 0
            assert card[side]["ret"] == pytest.approx(card[side]["nav"] / BANK - 1)
    assert db.conn.execute(
        "SELECT COUNT(*) FROM sim.alerts WHERE run=%s AND code='depth-gap-F-2' AND closed IS NULL",
        (db.run,),
    ).fetchone() == (1,)
    assert db.verify(e.state) == db.journal_size()
    s, st = db.load()
    restored = Engine(db, api, s, st)
    assert not tick(restored, 3, 700)
    for i in range(4, 25):
        assert tick(restored, i)
    assert db.recent("daily")[0][2][F]["slippage"] > 0
    assert db.verify(restored.state) == db.journal_size()


def test_branch_existing_inventory_missing_depth_then_independent_funding(runner, monkeypatch):
    """Fork funded positions. Force disjoint inventories and a late shadow-only settlement."""
    from paper import bookfill
    from paper.engine import held

    e, d = runner, runner.api.start
    start = d + DAY
    monkeypatch.setattr(bookfill, "START", start)
    for i in range(24):
        assert tick(e, i)
    assert "shadow" not in e.state and e.db.view("comparison")["asof"] is None
    existing = held(e.state)
    assert existing and all(b["trades"] for b in e.state["books"].values())
    old = e.state["books"]["C_base"]
    symbol = next(k for k in sorted(e.api.px) if k not in existing and e.api.px[k] > 0.1)
    # Pin a changed selection on the already observed signal day, not the next day's prices.
    sig = e.market["recent"][-1]
    sig["targets"] = {name: {symbol: 0.1} for name in BOOKS}
    sig["listings"][symbol] = e.api.rules[symbol]["id"]
    assert tick(e, 24)
    z = e.state["shadow"]
    assert z["books"] == e.state["books"] and z["books"] is not e.state["books"]
    assert z["books"]["C_base"]["qty"] == old["qty"]
    initial_pair = e.db.view("comparison")
    assert initial_pair["start"] == initial_pair["asof"] == start
    for name in BOOKS:
        card = initial_pair["cards"][name]
        assert card["base"] == pytest.approx(e.db.recent("daily")[0][2][name]["nav"])
        assert card["primary"] == card["shadow"]
        assert card["primary"]["ret"] == 0
    assert e.db.verify(e.state) > 0
    assert tick(e, 25) and tick(e, 26)
    d1 = e.db.recent("decision")[-1][2]
    assert d1["units"] == d1["shadow_units"]
    assert all(o["model"] == bookfill.MODEL for batch in e.state["pending"].values() for o in batch)
    assert all("model" not in o for batch in e.state["shadow"]["pending"].values() for o in batch)
    saved, market = e.db.load()
    e = Engine(e.db, e.api, saved, market)
    # No depth evidence. The primary neither exits nor enters via the legacy fallback.
    assert tick(e, 27) and not tick(e, 27)
    assert held(e.state) == existing
    assert held(e.state["shadow"]) == {symbol}
    assert e.db.verify(e.state) == e.db.journal_size()
    pair = e.db.view("comparison")["cards"]["C_base"]
    assert pair["primary"]["ratio"] == 0 and pair["shadow"]["ratio"] > 0
    stamp = start + 3 * HOUR
    original = e.api.rates
    late = dict(symbol=symbol, t=stamp, ms=stamp * 1000, rate=0.005, price=e.api.px[symbol])

    async def revised(t, end, allowed):
        result = await original(t, end, allowed)
        if t == stamp and symbol in allowed:
            result[symbol, t] = late
        return result

    monkeypatch.setattr(e.api, "rates", revised)
    before = e.state["shadow"]["books"]["C_base"]
    assert tick(e, 28)
    expected = before["funding"] - before["qty"][symbol] * late["rate"] * late["price"]
    assert e.state["shadow"]["books"]["C_base"]["funding"] == pytest.approx(expected)
    assert (
        e.db.view("comparison")["cards"]["C_base"]["primary"]["funding"]
        == pair["primary"]["funding"]
    )
    for i in range(29, 49):
        assert tick(e, i)
    assert e.db.verify(e.state) == e.db.journal_size()
    assert len(e.db.recent("shadow_events")) == len(e.db.recent("paired_hour")) == 25
    assert len(e.db.recent("shadow_daily")) == 1
    assert e.db.view("comparison")["start"] == start
    assert e.db.recent("decision")[-1][2]["units"] != e.db.recent("decision")[-1][2]["shadow_units"]
    saved, _ = e.db.load()
    saved["shadow"]["books"]["C_base"]["cash"] += 1
    with pytest.raises(Incomplete, match="shadow"):
        e.db.verify(saved)


def test_shadow_only_feed_outage_retains_last_pair_without_gating_primary(runner, monkeypatch):
    from paper import bookfill
    from paper.engine import ShadowGap, held

    e, d = runner, runner.api.start
    monkeypatch.setattr(bookfill, "START", d)
    for h in range(4):
        assert tick(e, h)
    # No depth observations, so only the VWAP side owns inventory.
    assert not held(e.state) and held(e.state["shadow"])
    old = e.db.view("comparison")
    original = e.api.ranges

    async def unavailable(keys, at):
        if keys:
            raise Incomplete("Unavailable shadow-only data")
        return {}

    monkeypatch.setattr(e.api, "ranges", unavailable)
    with pytest.raises(ShadowGap):
        tick(e, 4)
    assert e.state["last_ts"] == d + 3 * HOUR and e.db.view("comparison") == old
    # Recovery before the cutoff keeps both books live.
    monkeypatch.setattr(e.api, "ranges", original)
    assert tick(e, 4, 60)
    old = e.db.view("comparison")
    monkeypatch.setattr(e.api, "ranges", unavailable)
    assert tick(e, 5, 301)
    assert e.db.view("comparison") == dict(old, halted=d + 5 * HOUR)
    assert len(e.db.recent("shadow_events")) == 5
    assert e.db.verify(e.state) == e.db.journal_size()
    s, st = e.db.load()
    e = Engine(e.db, e.api, s, st)
    monkeypatch.setattr(e.api, "ranges", original)
    for h in range(6, 28):
        assert tick(e, h)
    assert e.db.verify(e.state) == e.db.journal_size()
    assert len(e.db.recent("shadow_events")) == 5
    assert e.state["cycles"] == 2 and e.state["gaps"] == 0
    assert e.db.view("comparison")["asof"] == d + 4 * HOUR
    assert e.db.conn.execute(
        "SELECT count(*) FROM sim.alerts WHERE run=%s AND code='shadow-halt' AND closed IS NULL",
        (e.db.run,),
    ).fetchone() == (1,)


def test_nav_history_uses_interval_end_and_has_no_daily_lookback_cap(runner):
    e = runner
    start = e.api.start
    last = start + 401 * DAY + 9 * HOUR
    rows = {k: dict(nav=1101.25, risk="omit") for k in BOOKS}
    with e.db.atomic():
        e.db.show("status", dict(start=start, last=last), last)
        for day in range(401):
            e.db.add("daily", start + day * DAY, rows)
        # Exclude an out-of-range slot, and don't expose an unconfirmed close.
        for offset in (0, 1, 25, 33, 31 * 24, 31 * 24 + 1):
            e.db.add("hour", last - offset * HOUR, rows)
    attempts.clear()
    with TestClient(app, base_url="https://testserver") as client:
        assert client.get("/api/nav").status_code == 401
        auth = client.post(
            "/login",
            headers={"origin": "https://testserver"},
            json={"password": os.environ["DASHBOARD_PASSWORD"]},
        )
        assert auth.status_code == 204
        response = client.get("/api/nav")
        assert response.status_code == 200 and response.headers["cache-control"] == "no-store"
        nav = response.json()
        assert nav["initial"] == BANK and nav["run"] == e.db.run and nav["start"] == start
        assert len(nav["days"]) == 401
        assert nav["days"][0]["t"] == start + DAY
        assert nav["days"][-1]["t"] == start + 401 * DAY
        assert [x["t"] for x in nav["hours"]] == [
            last - i * HOUR for i in (31 * 24 - 1, 32, 24, 0)
        ]
        assert nav["hours"][-1] == dict(t=last, **dict.fromkeys(BOOKS, 1101.25))


def test_funding_interval_change_restarts_and_catches_up_without_makeup_orders(runner, monkeypatch):
    """The exchange changed a held contract from hourly at 12 UTC to four-hourly."""
    from paper import bookfill

    e, api, db = runner, runner.api, runner.db
    day = api.start + DAY
    monkeypatch.setattr(bookfill, "START", day)
    for i in range(24):
        assert tick(e, i)
    k = next(k for k in e.state["books"]["C_base"]["qty"] if k != "BTCUSDT")
    sig = e.market["recent"][-1]
    sig["targets"] = {name: {k: 0.1} for name in BOOKS}
    sig["listings"][k] = api.rules[k]["id"]
    for i in range(24, 36):
        assert tick(e, i)
    due = day + 13 * HOUR
    following = day + 16 * HOUR
    prices, rates = api.prices, api.rates

    async def forecast(rules):
        rows = await prices(rules)
        if due - HOUR <= api.now() < due:
            rows[k]["next"] = due
        return rows

    async def published(start, end, allowed):
        rows = await rates(start, end, allowed)
        if k in allowed and start <= due - HOUR < end:
            t = due - HOUR
            rows[k, t] = dict(symbol=k, t=t, ms=t * 1000, rate=-0.0001, price=api.px[k])
        return rows

    proof = dict(symbol=k, expected=due, next=following, previous=due - HOUR, interval=4)
    verified = False

    async def verify_reschedule(symbol, ts, listing):
        assert (symbol, ts, listing) == (k, due, api.rules[k]["id"])
        return proof if verified else None

    monkeypatch.setattr(api, "prices", forecast)
    monkeypatch.setattr(api, "rates", published)
    monkeypatch.setattr(api, "verify_reschedule", verify_reschedule, raising=False)
    assert tick(e, 36)
    assert e.state["expected"][k] == due
    count = db.journal_size()
    with pytest.raises(Incomplete):
        tick(e, 37, 100)
    assert e.state["next"] == due and db.journal_size() == count
    assert not db.has("funding_reschedule", due)

    # A worker restart after 20 hours of downtime must start at the checkpoint.
    saved, market = db.load()
    e = Engine(db, api, saved, market)
    verified = True
    assert tick(e, 57)
    assert db.journal_size() == count and db.recent("shadow_events", due, due)[0][2] == []
    record = db.recent("funding_reschedule", due, due)[0][2]
    assert len(record) == 1 and record[0]["symbol"] == k and record[0]["next"] == following
    assert e.state["next"] == due + HOUR
    # Reopen the database after recording the reschedule, before the next payment.
    saved, market = db.load()
    assert db.verify(saved) == count
    e = Engine(db, api, saved, market)
    for i in range(38, 58):
        assert tick(e, 57) and e.state["last_ts"] == api.start + i * HOUR
    assert not tick(e, 57)
    assert len(db.recent("funding_reschedule")) == 1
    assert db.conn.execute(
        """SELECT ts FROM sim.journal WHERE run=%s AND account='C_base'
           AND kind='fund' AND symbol=%s AND ts BETWEEN %s AND %s ORDER BY ts""",
        (db.run, k, due, following),
    ).fetchall() == [(following,)]
    payments = [
        event["ts"]
        for _, _, batch in db.recent("shadow_events", due, following)
        for name, event in batch
        if name == "C_base" and event["symbol"] == k and event["kind"] == "fund"
    ]
    assert payments == [following]

    missed = day + DAY
    assert db.has("origin", missed) and not db.has("decision", missed)
    for kind in ("intent", "fills", "shadow_intent", "shadow_fills"):
        assert not db.recent(kind, missed)
    windows = db.recent("summary", missed)
    assert [(r["side"], r["committed"]) for _, _, r in windows] == [("cut", False), ("add", False)]
    assert e.state["gaps"] == 2 and e.state["cycles"] == 2
    assert e.state["last_check"] >= missed + 9 * HOUR
    assert db.verify(e.state) == db.journal_size() == e.state["checked"]
    assert db.view("comparison")["asof"] == missed + 9 * HOUR
    report(db, missed, e.state, api.now())
    assert db.recent("report", missed)[0][2]["complete"] is False
