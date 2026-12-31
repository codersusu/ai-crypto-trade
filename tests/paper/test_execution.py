"""Forward-only observations. No exchange keys or network."""

import asyncio

import pytest

from paper.execution import Capture, Depth, Prints, child_stats, quality, split
from paper.market import Public


def order(delta=10, side="add"):
    return dict(
        symbol="DEMOUSDT",
        delta=delta,
        step=0.1,
        min_qty=0.2,
        threshold=5,
        ref=10,
        side=side,
        reason=None,
    )


def snap(t=0):
    return dict(
        bids=[[10, 4], [9, 9]],
        asks=[[10.1, 3], [10.2, 2]],
        seq=11,
        exchange=10000 + t,
        observed=10020 + t,
        received=10020 + t,
        anchor=10,
        gaps=0,
    )


def update(start, end, previous, t=10100):
    return dict(U=start, u=end, pu=previous, T=t, b=[["10", "2.5"]], a=[["10.1", "4.1"]])


def test_splits_are_fixed_on_whole_lots():
    for k in range(5, 101):
        o = order(-k / 10)
        values = split(o)
        assert len(values) == min(k // 5, 4)
        assert sum(values.values()) == pytest.approx(k / 10)
        assert min(values.values()) >= 0.5
        assert all(abs(q * 10 - round(q * 10)) < 1e-10 for q in values.values())
    assert len(split(order(1.0))) == 2 and len(split(order(1.0, "cut"))) == 4
    assert split(dict(order(), reason="minimum")) == {}


def test_book_sync_gap_and_recovery():
    d = Depth()
    d.push(update(1, 8, 0), 10005)
    d.push(update(9, 12, 8), 10101)
    d.pin(snap())
    assert d.snapshot(10106)["bids"][0] == (10, 2.5)
    assert d.snapshot(10009) is None and d.snapshot(13000) is None
    d.push(update(14, 15, 13), 10200)
    assert d.snapshot(10201) is None and d.gaps == 1
    d.pin(dict(snap(), seq=14))
    assert d.snapshot(10201)["seq"] == 15
    d.push(dict(update(16, 16, 15), b=[["10", "0"]]), 10202)
    assert d.snapshot(10203)["bids"][0][0] == 9


def test_scenarios_account_for_price_side_time_and_visible_queue():
    t0 = 10520
    # Aggressor sales consume 4 lots ahead, then 3 at the bid. Other prints are ineligible.
    trades = [
        [t0 + 100, 1, 10.1, 30, True, 0],
        [t0 + 200, 2, 10, 30, False, 0],
        [t0 + 300, 3, 10, 5, True, 0],
        [t0 + 400, 4, 9.9, 2, True, 0],
        [t0 + 30001, 5, 10, 30, True, 0],
    ]
    r = child_stats(order(8), 8, snap(), snap(500), trades)
    assert r["aggressive"] == 5 and r["px"] == pytest.approx(10.14)
    assert r["lower"] == 3 and r["upper"] == 7 and r["first"] == 300 and r["complete"] is None
    short = child_stats(order(-2), 2, snap(), snap(500), [[t0 + 700, 6, 10.1, 5, False, 0]])
    assert short["aggressive"] == 2 and short["lower"] == 2 and short["complete"] == 700
    assert short["slip"] > 0 and short["side"] == -1
    bad = child_stats(order(), 2.5, snap(), dict(snap(500), gaps=1), trades)
    assert bad["state"] == "gap"
    assert child_stats(order(), 2.5, snap(), snap(400), trades)["state"] == "gap"
    assert child_stats(order(), 0.4, snap(), snap(500), trades)["state"] == "minimum"


def test_agg_sequence_and_observation_denominators():
    tape = Prints()
    row = dict(a=19, T=11000, q=10, nq=3, p="10", m=True)
    tape.push(row, 11100)
    tape.push(row, 11101)
    assert len(tape.rows) == 1 and tape.rows[0][3] == 3
    tape.push(dict(row, a=21), 11200)
    assert tape.broken
    actual = child_stats(order(), 2.5, snap(), snap(500), [])
    z = quality([order()], [actual])
    assert z["ratio"] == 0.25 and z["coverage"] == 0.25 and z["unknown"] == 3
    assert z["timeout"] == 1 and z["lower"] == 0 and z["first"] is None
    assert z["costs"]["2"] < z["costs"]["10"]


def test_observation_worker_with_delayed_quotes(monkeypatch):
    class Fixed:
        many = Public.many
        clock = 10020

        def now(self):
            return self.clock / 1000

    a = Fixed()
    x = Capture(a, ["S"])

    async def stream(market):
        x.live.add("market" if market else "public")
        await asyncio.Event().wait()

    async def ready(at):
        await asyncio.sleep(0)
        x.books["S"].pin(snap())
        x.books["S"].push(update(10, 12, 5, t=10000), 10020)

    async def wait(until):
        a.clock = until
        if until > 20000:
            x.prints["S"].push(dict(a=1, T=11000, q=7, p="10", m=True), 11050)

    monkeypatch.setattr(x, "stream", stream)
    monkeypatch.setattr(x, "ready", ready)
    monkeypatch.setattr(x, "wait", wait)
    a.clock = 5000
    src = asyncio.run(x.observe(10020))["S"]
    assert src["active"]["observed"] == 10520 and src["trades"][0][3] == 7


def test_shortfall_waterfall_preserves_target_dollars():
    from paper.monitor import shortfall

    o = dict(order(3.2), diff=6.7, scale=0.8, budget=32.4)
    f = dict(qty=0, reason="minimum")
    result = shortfall(o, f, dict(size=4600))
    assert result == pytest.approx(
        dict(collateral=13.4, capacity=21.2, rounded=0.4, hour_limit=28, post_min=4)
    )
    assert sum(result.values()) == pytest.approx(67)
    assert shortfall(dict(o, reason="contract", delta=0), f, {}) == {"contract": 67}
    small = dict(order(0.3), diff=0.33, scale=1, budget=3.3, reason="minimum", delta=0)
    assert shortfall(small, f, {}) == pytest.approx(dict(rounded=0.3, minimum=3))
    partial = shortfall(o, dict(qty=2, reason="hour_limit"), dict(size=20400))
    assert sum(partial.values()) == pytest.approx(47)
    assert partial["hour_limit"] == 12


def test_add_probe_uses_held_and_earlier_slot_symbols_without_f(monkeypatch):
    from contextlib import nullcontext

    from paper.bookfill import DEPTH_AT, MODEL, START
    from paper.execution import probe

    class Fixed:
        def now(self):
            return START + DEPTH_AT[1] - 25

    seen = set()
    stored = {}

    class Store:
        atomic = staticmethod(nullcontext)

        def has(self, kind, t, tag):
            return False

        def add(self, kind, t, rows, tag, now):
            stored[kind] = rows

    def marks(keys, at):
        seen.update(keys)
        return {k: dict(ts=at, price=10) for k in keys}

    async def observe(self, at):
        assert set(self.books) == {"A", "B"}
        self.f_marks = dict(at=at, values=self.mark_reader(at / 1000))
        return {k: dict(arrival=snap(), active=snap(500), trades=[]) for k in self.books}

    monkeypatch.setattr(Capture, "observe", observe)
    s = dict(
        last_ts=START,
        books={"C_base": {"qty": {"OLD": 1}}, "E_base": {"qty": {}}},
        pending={
            "C_base": [
                dict(order(), symbol="A", model=MODEL),
                dict(order(0.6), symbol="EARLY", model=MODEL),
            ],
            "E_base": [dict(order(), symbol="B", model=MODEL)],
            "F_base": [],
        },
    )
    asyncio.run(probe(Store(), Fixed(), s, marks))
    assert seen == {"A", "B", "EARLY", "OLD"}
    assert set(stored["f_marks"]["values"]) == seen
    assert set(stored["probe_inputs"]) == {"A", "B"}
