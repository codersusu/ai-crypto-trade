"""Accelerated PostgreSQL acceptance test with archived R12 market observations.

Separate run and test DB only. Model checks advance a clock, never send Telegram
or publish a dashboard. This is a systems test, not a forward return series.
"""

import asyncio
import os
import secrets
import sys
from functools import lru_cache

import numpy as np
from margin12 import Engine as Oracle
from plan12 import ROOT

sys.path.insert(0, str(ROOT))
from paper import BOOKS, DAY, HOUR, daystr
from paper.db import Store, connect
from paper.engine import Engine, initial
from paper.market import refresh, seed
from paper.monitor import cohort, liquidity, report
from paper.strategy import initial as empty


class Tape:
    """Expose the same interfaces as public data, refusing a future observation."""

    def __init__(self, source):
        m = self.m = source.m
        self.h = source.h
        self.dates = m.date.to_numpy().astype("datetime64[D]").astype("i8") * DAY
        self.first = int(self.dates[0])
        self.keys = [str(v) + "USDT" for v in m.symbols]
        self.index = {k: j for j, k in enumerate(self.keys)}
        new = m.valid.copy()
        new[1:] &= ~m.valid[:-1]
        self.listed = np.maximum.accumulate(np.where(new, self.dates[:, None] * 1000, 0), axis=0)
        pay = m.pay
        self.order = np.argsort(pay.day, kind="stable")
        self.loc = np.searchsorted(pay.day[self.order], np.arange(m.t + 1))
        self.ts = 0
        self.payments = lru_cache(maxsize=3)(self.payments)

    def now(self):
        return self.ts

    def row(self, ts):
        assert ts <= self.ts
        return (ts - self.first) // DAY

    def catalog(self, d):
        assert self.row(self.ts) == d
        m = self.m
        result = {}
        for j in np.flatnonzero(m.valid[d] | m.valid[d - 1]):
            active = bool(m.valid[d, j])
            minimum, step, limit = map(float, m.rule[j])
            result[self.keys[j]] = dict(
                id=int(self.listed[d, j]),
                step=step,
                min_qty=step,
                max=limit,
                min=minimum,
                status="TRADING" if active else "SETTLING",
                end=4_000_000_000 if active else int(self.dates[d]),
            )
        return result

    def payments(self, d):
        pay = self.m.pay
        x = {}
        for i in self.order[self.loc[d] : self.loc[d + 1]]:
            k = self.keys[pay.asset[i]]
            t = int(self.dates[d]) + int(pay.hour[i]) * HOUR
            x[k, t] = dict(
                symbol=k, t=t, ms=t * 1000, rate=float(pay.rate[i]), price=float(pay.settle[i])
            )
        return x

    async def rates(self, start, end, allowed):
        assert end <= self.ts + HOUR and start <= self.ts
        return {
            (k, t): v
            for (k, t), v in self.payments(self.row(start)).items()
            if k in allowed and start <= t < end
        }

    async def bars(self, k, start, count, width=HOUR):
        assert count == 1 and start + width <= self.ts
        j = self.index[k]
        d = self.row(start)
        m = self.m
        assert m.valid[d, j], (daystr(start), k)
        if width == DAY:
            return [
                dict(close=float(m.close[d, j]), quote=float(m.quote[d, j]), buy=float(m.taker[d, j]))
            ]
        return [dict(vwap=float(self.h.px[m.addr[d, j], int(start % DAY // HOUR)]))]

    async def many(self, keys, fn):
        return {k: await fn(k) for k in sorted(keys)}

    async def opens(self, keys, t):
        return {k: float(self.m.open[self.row(t), self.index[k]]) for k in keys}

    async def prices(self, rules):
        d = self.row(self.ts)
        hh = self.ts % DAY // HOUR
        m = self.m
        return {
            k: dict(
                price=float(m.open[d, j] if hh == 0 else self.h.mc[m.addr[d, j], hh - 1]),
                ts=self.ts,
                next=0,
            )
            for k, r in rules.items()
            if r["status"] == "TRADING" and (j := self.index[k]) >= 0
        }

    async def candles(self, keys, t):
        assert t + HOUR <= self.ts
        d, h = self.row(t), t % DAY // HOUR
        return {
            k: dict(
                price=float(self.h.px[self.m.addr[d, self.index[k]], h]),
                size=float(self.h.cap[self.m.addr[d, self.index[k]], h]),
            )
            for k in keys
        }

    async def ranges(self, keys, t):
        assert t + HOUR <= self.ts
        d, h = self.row(t), t % DAY // HOUR
        result = {}
        for k in keys:
            j = self.index[k]
            a = self.m.addr[d, j]
            assert a >= 0
            lo, hi = self.h.lo[a, h], self.h.hi[a, h]
            if not (hi >= lo > 0):
                lo, hi = self.m.low[d, j], self.m.high[d, j]
            result[k] = dict(
                low=float(lo),
                high=float(hi),
                close=float(self.m.mark[d, j] if h == 23 else self.h.mc[a, h]),
            )
        return result


async def run():
    url = os.environ["TEST_DATABASE_URL"]
    if os.getenv("DATABASE_URL") == url:
        raise ValueError("Use a separate test database")
    source = Oracle()
    tape = Tape(source)
    m = tape.m
    start = m.date.get_loc("2026-07-01")
    stop = m.t - 1
    refs = {k: source.run(k, (start, stop - 1), trace=True) for k in BOOKS}
    assert all(not x.stop for x in refs.values())
    ref = seed()["alpha"]
    state = empty()
    state.update(asof=int(tape.dates[start - 480]), bound=True)
    for d in range(start - 478, start + 1):
        tape.ts = int(tape.dates[d]) + 25
        await refresh(tape, state, tape.catalog(d), tape.ts - 25 - DAY)
    period = stop - start
    trial = "archive-check-" + secrets.token_hex(5)
    print("Archive clock", trial, period, "days", flush=True)
    with connect(url) as c:
        db = Store(c, trial)
        assert db.elect()
        s, _ = db.setup(initial(tape.ts), tape.ts)
        e = Engine(db, tape, s, state)
        await e.warm(tape.catalog(start))
        errors = []
        restarts = 0
        for d in range(start, stop + 1):
            t = int(tape.dates[d])
            tape.ts = t + 25
            rules = tape.catalog(d)
            for hh in range(24 if d < stop else 1):
                tape.ts = t + hh * HOUR + 25
                assert await e.step(rules, await tape.prices(rules))
                assert not await e.step(rules, {})
                if hh == 0 and d > start:
                    record = db.recent("daily", t - DAY, t - DAY)[0][2]
                    for name, expected in refs.items():
                        delta = abs(record[name]["nav"] - expected.series("nav")[d - start - 1])
                        errors.append(delta)
                        assert delta < 1e-7, (daystr(t - DAY), name, delta)
                if hh == 2 and (d - start) % 10 == 0:
                    s, st = db.load()
                    assert s == e.state and st == e.market
                    e = Engine(db, tape, s, st)
                    restarts += 1
                if hh == 3:
                    tape.ts = t + 3 * HOUR + 610
                    await cohort(db, tape, rules, t, ref)
                    await liquidity(db, tape, e.state, t)
                    report(db, t, e.state, tape.ts)
            if (d - start) % 20 == 0:
                print(daystr(t), e.state["cycles"], "cycles", "error", max(errors or [0.0]), flush=True)
        assert e.state["cycles"] == period and not e.state["gaps"]
        n = db.verify(e.state)
        reports = db.recent("report")
        assert len(reports) == period
        for i, (_, _, r) in enumerate(reports):
            assert all(v["ready"] == (i >= 30) for v in r["carry"].values())
            assert r["complete"]
            # The tape has no live order book. Simulated web stream coverage must stay missing.
            assert all(not e["probe"]["seen"] for e in r["execution"].values())
            for stats in r["execution"].values():
                assert abs(stats["desired"] - stats["notional"] - sum(stats["missed"].values())) < 1e-6
        assert len(db.recent("alpha")) == 3 * sum(period - h for h in (1, 3, 7))
        expected = sum(len(s.trades) for s in refs.values())
        actual = c.execute(
            "SELECT COUNT(*) FROM sim.journal WHERE run=%s AND kind<>'fund'", (trial,)
        ).fetchone()[0]
        assert actual == expected, (expected, actual)
        print(
            "PASS",
            len(errors),
            "NAVs",
            max(errors),
            "max difference",
            restarts,
            "restores",
            n,
            "journal entries",
            actual,
            "trades",
            len(db.recent("alpha")),
            "labels",
            len(db.recent("monthly")),
            "month ends",
            flush=True,
        )


if __name__ == "__main__":
    asyncio.run(run())
