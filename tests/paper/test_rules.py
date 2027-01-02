import asyncio
import math
from statistics import median

import pytest

from paper import BANK, BOOKS, DAY, HOUR
from paper.alpha import mature, observation, spearman, summarize, window
from paper.engine import (
    apply_rates,
    initial,
    retire,
    risk_during,
    schedule,
)
from paper.ledger import (
    Incomplete,
    book,
    funding,
    orders,
    replay,
    settle,
    snapshot,
    stress,
    target,
    trade,
)
from paper.market import (
    PATHS,
    Public,
    bar,
    funding_flag,
    marks,
    payment,
    seed,
)
from paper.monitor import walk
from paper.strategy import accounts, advance, guard
from paper.strategy import initial as blank

K = "TESTUSDT"
RULE = {
    "step": 0.1,
    "min_qty": 0.1,
    "max": 10000.0,
    "min": 5.0,
    "id": 1,
    "status": "TRADING",
    "end": 4000000000,
}


def test_frozen_set_and_time():
    z = seed()
    s = z["state"]
    assert tuple(BOOKS) == ("C_base", "E_base", "C_guard", "E_long150", "F_base", "CF_guard")
    assert len(z["alpha"]) == 18 and len(s["prior"]) == 365
    a, b = s["recent"]
    assert b["day"] - a["day"] == DAY and b["day"] == s["asof"]
    assert set(a["targets"]) == set(BOOKS)
    assert b["prior"] == pytest.approx(median(s["prior"][:-1]), abs=0.001)
    for x in s["recent"]:
        assert all(w <= 0.15 and w >= -0.05 for w in x["targets"]["CF_guard"].values())
        assert sum(-v for v in x["targets"]["CF_guard"].values() if v < 0) <= 0.3000000001


def test_combine_net_before_clamp_and_long_only_boost():
    c = {K: 0.10, "X": -0.05}
    e = {K: 0.2, "X": -0.05}
    f = {K: -0.10, "Y": 0.2}
    v = accounts(c, e, f, True)
    assert v["CF_guard"] == pytest.approx({K: 0.12, "X": -0.05, "Y": 0.08})
    assert v["C_guard"] == {K: 0.15, "X": -0.05}
    assert v["E_long150"] == pytest.approx({K: 0.30, "X": -0.05})
    assert sum(guard({k: -0.10 for k in range(10)}, True).values()) == pytest.approx(-0.30)
    assert "L_base" not in v and v["F_base"][K] < 0


def test_utc_calendar_and_relisting():
    z = blank()
    row = (1.0, 1e8, 5e7, 2, 100, 0)
    for d in range(90):
        a = advance(z, d * DAY, {K: row})
    assert a["eligible"] == 1
    assert advance(z, 90 * DAY, {K: (*row[:4], 101, 0)})["eligible"] == 0
    assert z["market"][K]["n"] == 1
    with pytest.raises(ValueError):
        advance(z, 92 * DAY, {})
    with pytest.raises(ValueError):
        advance(z, 91 * DAY, {K: (1.0, 5.0, 6.0, 1, 1, 1)})


def test_date_lock_and_no_substitution():
    s = initial(1)
    g = dict(
        day=0,
        eligible=111,
        hot=6,
        groups={},
        strength=0.2,
        prior=0.1,
        strong=True,
        listings={K: 99},
        targets={n: {K: 0.4} for n in BOOKS},
    )
    with pytest.raises(Incomplete):
        schedule(s, 3 * DAY, g, dict(day=DAY, adv={}), {K: RULE}, {K: 10.0})
    d = schedule(s, 2 * DAY, g, dict(day=DAY, adv={}), {K: RULE}, {K: 10.0})
    assert d["excluded"] == [K] and not any(d["units"].values())


def test_costs_partial_volume_minimum_and_flips():
    b = book()
    goal = target(b, {K: 0.1}, {K: 10.0})

    def plan(side, want, adv=2e6):
        return orders("C_base", b, {K: want}, {K: 10.0}, {K: adv}, {K: RULE}, {}, side)

    assert plan("add", 0.4)[0]["reason"] == "minimum"
    assert plan("add", 1.0, 0)[0]["reason"] == "capacity"
    o = plan("add", goal[K])[0]
    assert o["delta"] == 10
    e, reason = settle(b, o, 11.0, 50000, 2, {})
    assert reason == "hour_limit" and e["units"] == 5
    assert e["fee"] == pytest.approx(55 * 0.0012 * (1 + 45 * math.sqrt(100 / 2e6)))
    assert not plan("add", -4)
    cut = plan("cut", -4)[0]
    assert cut["goal"] == 0 and cut["delta"] == -5
    settle(b, cut, 12.0, 1e8, 3, {})
    assert b["realized"] == pytest.approx(5.0)
    assert plan("add", -4)[0]["delta"] == -4.0
    assert snapshot(b, {})["nav"] == pytest.approx(BANK + 5 - b["fees"])


def test_stressed_survival_and_funding_before_orders():
    b = book()
    e = trade(b, K, -20.0, 10.0, 1.0, 0.1, 1, 100, "add")
    f = funding(b, K, 0.01, 11.0, 200)
    assert f["cashflow"] == pytest.approx(2.2)
    assert snapshot(b, {K: 11.0})["nav"] == pytest.approx(981.2)
    assert stress(b, {K: 10.0}, {K: 12.0}, credit=2.2)["single"] < 0
    assert stress(b, {K: 10.0}, {K: 100.0})["room5"] < 0
    assert stress(b, {K: 10.0}, {K: 12.0}, [e], 2.2)["room5"] == pytest.approx(947.0)
    c = book()
    replay(c, e)
    replay(c, f)
    assert b == c
    with pytest.raises(Incomplete):
        replay(c, e)
    with pytest.raises(Incomplete):
        snapshot(b, {})


def test_capacity_scale_and_pending_risk():
    b = book()
    o = orders("C_base", b, {K: -120.0}, {K: 10.0}, {K: 2e7}, {K: RULE}, {}, "add")[0]
    assert o["scale"] == pytest.approx(1000 / 1200 / 1.0246)
    assert risk_during(b, {K: 10.0}, [o])["broad"] < 0 and not b["qty"]
    high = orders("E_long150", b, {K: 120.0}, {K: 10.0}, {K: 2e7}, {K: RULE}, {}, "add")[0]
    assert high["scale"] == 1.0


def test_terminal_requires_confirmation():
    s = initial(0)
    trade(s["books"]["F_base"], K, 3.0, 10.0, 0.0, 0.1, 1, 0, "add")
    s["closed"] = {K: 9.0}
    with pytest.raises(Incomplete):
        retire(s, {}, HOUR)
    with pytest.raises(Incomplete):
        retire(s, {K: {**RULE, "id": 2}}, HOUR)
    assert retire(s, {K: {**RULE, "end": HOUR, "status": "SETTLING"}}, HOUR)[0][1][
        "fee"
    ] == pytest.approx(1.35)
    assert not s["books"]["F_base"]["qty"]


def test_only_completed_data_and_public_prices():
    x = [0, 5, 7, 3, 6, 9, 3599999, 45, 11, 0, 20]
    assert bar(x, 0, HOUR, HOUR)["vwap"] == 5.0
    with pytest.raises(Incomplete):
        bar(x, 0, HOUR, HOUR - 1)
    assert bar(x, 0, HOUR, 1, False) == 5.0
    with pytest.raises(Incomplete):
        marks([{"time": 0, "symbol": "BTCUSDT"}], {"BTCUSDT"}, 60)
    assert not set(("order", "account", "leverage", "userTrades", "positionRisk")) & PATHS

    async def blocked():
        a = Public()
        try:
            with pytest.raises(ValueError):
                await a.get("../order")
        finally:
            await a.close()

    asyncio.run(blocked())


def test_hour_settlement_special_non_crypto_filtered():
    payload = dict(symbol=K, fundingTime=HOUR * 1000 + 3, fundingRate="0.00015", markPrice="10.2")
    x = payment(payload)
    assert funding_flag([x], 0) == (2, HOUR)
    assert funding_flag([{**x, "t": 8 * HOUR}], 0) == (1, 8 * HOUR)

    class Mock:
        async def get(self, *a, **kw):
            return [
                payload,
                dict(payload, symbol="MUUSDT"),
                dict(payload, symbol="MUUSDT", rateType="Special"),
            ]

        def now(self):
            return 5000

    assert asyncio.run(Public.rates(Mock(), HOUR, 2 * HOUR, {K})) == {(K, HOUR): x}
    with pytest.raises(Incomplete):
        asyncio.run(Public.rates(Mock(), HOUR, 2 * HOUR, {K, "MUUSDT"}))
    with pytest.raises(Incomplete):
        apply_rates(initial(0), HOUR, {}, {K})


def test_missing_tails_and_no_forward_alpha():
    names = [str(i) for i in range(12)]
    scores = {k: i for i, k in enumerate(names)}
    close = {k: 10.0 for k in names}
    entry = {k: 11.0 for k in names}
    exit_ = {k: 11.0 + i for i, k in enumerate(names)}
    z = observation("C", scores, close, entry, exit_)
    assert z["ic"] == pytest.approx(1.0) and z["spread"] > 0
    del exit_["11"]
    censored = observation("C", scores, close, entry, exit_)
    assert censored["spread"] is None and censored["paired"] == 11
    assert spearman([1.0, 1.0], [2.0, 4.0]) is None
    c = dict(groups={"C": scores}, closes=close, entry=entry, listings={k: 1 for k in names})
    assert not list(mature(0, c, {0: c}))
    assert [r["h"] for r in mature(3 * DAY, c, {0: c})] == [3]
    assert not window([dict(**z, day=i * DAY) for i in range(30)], 30 * DAY, 30)["ready"]
    rows = [dict(z, ic=-1, spread=-0.4, early=0.4, day=i * DAY, pool="C", h=1) for i in range(30)]
    ref = {"C/1/30": dict(ic=dict(p10=0), spread=dict(p10=0), early=dict(p90=0.3))}
    r = summarize(rows, ref, 29 * DAY)["C/1/30"]
    assert r["ready"] and r["weak"] and r["crowding"]


def test_visible_depth_does_not_invent_liquidity():
    quote = {"asks": [[11, 1], [12, 2]], "bids": [[9, 20]], "exchange": 5, "received": 6, "seq": 1}
    d = walk({"symbol": K, "delta": 40}, quote)
    assert d["intended"] == 10 and d["qty"] == 3 and d["price"] == pytest.approx(35 / 3)
    assert d["slip"] > 0


def test_exit_windows_respect_both_caps_and_unknown():
    from paper.monitor import exit_estimates

    s = initial(0)
    s["work"] = {"opens": {K: 10.0}, "rules": {K: RULE}, "adv": {K: 200000}}
    trade(s["books"]["F_base"], K, 10.0, 10.0, 0.0, 0.1, 1, 0, "add")
    assert exit_estimates(s, {})["F_base"][K]["windows"] is None
    assert exit_estimates(s, {K: {"size": 20000}})["F_base"][K]["windows"] == 5
    assert exit_estimates(s, {K: {"size": 1e7}})["F_base"][K]["windows"] == 3
    assert exit_estimates(s, {K: {"size": 1}})["F_base"][K]["status"] == "blocked"


def test_railway_secret_separation(monkeypatch):
    from ops.railway import DB, WEB, WORKER, config, settings

    monkeypatch.setenv("RAILWAY_API_TOKEN", "platform-only")
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "worker-only")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "123456")
    web, worker, db = [config(s, {}, "https://demo.invalid") for s in (WEB, WORKER, DB)]
    assert "platform-only" not in repr([web, worker, db])
    assert "worker-only" not in repr([web, db]) and "worker-only" in repr(worker)
    assert web["PAPER_RUN"] == worker["PAPER_RUN"] and "DATABASE_URL" not in web
    assert "DASHBOARD_PASSWORD" not in worker
    assert all(not settings(s, "test")["sleepApplication"] for s in (WEB, WORKER, DB))
    for k, obj in zip((WEB, WORKER, DB), (web, worker, db), strict=True):
        # The platform uses merge-only upserts. Existing optional secrets are never rewritten.
        assert obj | config(k, obj, "https://demo.invalid") == obj


def test_public_stream_monotone_and_stale_rest_fallback():
    from paper.market import MarkStream

    keys = {"BTCUSDT", K}
    ws = MarkStream()
    rest = {
        K: dict(price=10.0, ts=100.0, next=3600),
        "BTCUSDT": dict(price=50000.0, ts=100.0, next=3600),
    }
    msg = dict(data=dict(s=K, E=101000, T=3600000, e="markPriceUpdate", p="12"))
    assert not ws.ingest(msg, {"BTCUSDT"}, 101)
    assert ws.ingest(msg, keys, 101)
    assert not ws.ingest(msg, keys, 102)
    new, report = ws.merge(rest, keys, 102)
    assert new[K]["price"] == 12 and rest[K]["price"] == 10
    assert report["recent"] == 1 and report["expected"] == 2
    assert ws.merge(rest, keys, 107)[0] == rest
    old = dict(data={**msg["data"], "E": 81000})
    assert not ws.ingest(old, keys, 102)
    assert ws.path(keys).startswith("wss://fstream.binance.com/market/stream?streams=")


def test_historical_close_retained_after_retirement():
    from paper.market import refresh

    class Adapter:
        many = Public.many

        def now(self):
            return 3 * DAY + 20

        async def bars(self, k, t, n, width):
            assert n == 1 and width == DAY and t == 2 * DAY
            return [dict(close=1.0, quote=1e7, buy=5.1e6)]

        async def rates(self, start, end, allowed):
            return {(k, start): dict(t=start, rate=0.0) for k in allowed}

    s = blank()
    s.update(asof=DAY, bound=True)
    rules = {K: {**RULE, "end": 3 * DAY, "status": "SETTLING"}, "BTCUSDT": RULE}
    pins = asyncio.run(refresh(Adapter(), s, rules, 2 * DAY))
    assert K in pins[0][1] and s["market"][K]["n"] == 1
    tiny = blank()
    tiny.update(asof=DAY, bound=True, market={"A": {}, "B": {}})
    with pytest.raises(Incomplete, match="catalog coverage"):
        asyncio.run(refresh(Adapter(), tiny, rules, 2 * DAY))


def test_watchdog_requires_recent_leader_heartbeat(monkeypatch):
    from paper import worker

    monkeypatch.setattr(worker, "HEALTH", dict(mode="leader", beat=worker.time.monotonic()))
    assert worker.recent_leader()
    worker.HEALTH["mode"] = "standby"
    assert not worker.recent_leader()
    worker.HEALTH.update(mode="leader", beat=worker.time.monotonic() - 46)
    assert not worker.recent_leader()


def test_funding_schedule_needs_independent_evidence_and_respects_listing():
    # Hourly at 12 UTC, schedule update 12:05, expected 13, now due at 16.
    start, due, nxt = 12 * HOUR, 13 * HOUR, 16 * HOUR
    update = (start + 300) * 1000

    class Feed:
        clock = due + 25
        info = [dict(symbol=K, fundingIntervalHours=4, updateTime=update)]
        times = [start]
        forecast = nxt
        stale = False

        def now(self):
            return self.clock

        async def get(self, name, **kwargs):
            if name == "fundingInfo":
                return self.info
            assert kwargs["symbol"] == K
            if name == "premiumIndex":
                return dict(
                    symbol=K,
                    nextFundingTime=self.forecast * 1000,
                    time=(self.clock - (50 if self.stale else 0)) * 1000,
                )
            assert name == "fundingRate" and kwargs["endTime"] <= self.clock * 1000
            return [
                dict(symbol=K, fundingTime=t * 1000 + 1, fundingRate="-0.0001", markPrice="0.15")
                for t in self.times
            ]

    feed = Feed()

    def check(symbol=K, at=due, listing=1):
        return asyncio.run(Public.verify_reschedule(feed, symbol, at, listing))

    assert check()["source"] == "announced"
    assert check("BTCUSDT") is None
    assert check(listing=start * 1000 + 1) is None
    feed.stale = True
    assert check() is None
    feed.stale = False
    feed.forecast = nxt + HOUR
    assert check() is None
    feed.clock = nxt + 100
    assert check() is None  # The later anchor must actually have settled.
    for times in ([], [nxt], [start, due], [start, start], [start, due, nxt]):
        feed.times = times
        assert check() is None
    feed.times = [start, nxt]
    assert check()["source"] == "settled" and check()["next"] == nxt
    assert check(at=nxt) is None
    for changed in (update - HOUR * 1000, (due + 1) * 1000, None):
        feed.info[0]["updateTime"] = changed
        assert check() is None
    feed.info = []
    assert check() is None
