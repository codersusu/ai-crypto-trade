"""Forward-only UTC scheduler. Financial state transitions happen once per UTC hour.

A transition first finalizes the previous hour's committed orders, then applies
the new hour's settlements to the resulting inventory, then opens the next
window. All I/O for that transition precedes the PostgreSQL transaction.
"""

from copy import deepcopy

from . import BOOKS, DAY, HOUR, VERSION, bookfill, daystr
from .ledger import (
    Incomplete,
    book,
    funding,
    orders,
    settle,
    snapshot,
    stress,
    target,
    trade,
)
from .market import active, daily, hourly, refresh

OPEN_GRACE = 180  # seconds after the boundary to observe newly finalized inputs
READY_BY = 45 * 60  # never arm a new cycle late in the first hour
SETTLE_LAG = 18


def initial(now):
    return dict(
        created=int(now),
        version=VERSION,
        books={name: book() for name in BOOKS},
        start=0,
        next=0,
        work={},
        pending={},
        expected={},
        closed={},
        credits={},
        cycles=0,
        gaps=0,
        last_check=None,
        last_ts=0,
        checked=0,
        rate_checked=0,
        late_rates=0,
        money={name: dict(funding=0.0, fees=0.0, terminal=0.0) for name in BOOKS},
    )


def held(s):
    return set().union(*(b["qty"] for b in s["books"].values()))


def requested(s):
    return {o["symbol"] for batch in s["pending"].values() for o in batch if not o["reason"]}


def risk_during(b, prices, pending):
    """Bound a partially executed hour at marks, separately from the closed-hour test."""
    x = deepcopy(b)
    fills = []
    for o in pending:
        if o["reason"]:
            continue
        px = prices[o["symbol"]]
        q = o["delta"]
        fills.append(
            trade(
                x, o["symbol"], q, px, abs(q) * px * o["fee_rate"], o["step"], o["listing"], 0, o["side"]
            )
        )
    return stress(x, prices, prices, fills)


def account_cards(s, prices):
    out = {}
    for name, b in s["books"].items():
        z = snapshot(b, prices)
        pending = s["pending"].get(name, [])
        risk = risk_during(b, prices, pending)
        z.update(
            risk=risk,
            limit=BOOKS[name][2],
            awaiting=sum(1 for o in pending if not o["reason"]),
            today=z["nav"] - b["last_nav"],
        )
        out[name] = z
    return out


def ledger_day(s, close):
    result = {}
    for name, b in s["books"].items():
        z = snapshot(b, close)
        prev = s["money"][name]
        change = {k: z[k] - prev[k] for k in prev}
        diff = z["nav"] - b["last_nav"]
        ret = diff / b["last_nav"] if b["last_nav"] > 0 else None
        b["last_nav"] = z["nav"]
        b["peak"] = max(b["peak"], z["nav"])
        b["low"] = min(b["low"], z["drawdown"])
        s["money"][name] = {k: z[k] for k in prev}
        result[name] = dict(
            nav=z["nav"],
            change=diff,
            ret=ret,
            **change,
            price=diff - change["funding"] + change["fees"] + change["terminal"],
            long=z["long"],
            short=z["short"],
            drawdown=z["drawdown"],
            low=b["low"],
            count=len(z["pos"]),
        )
        if name == bookfill.F and s.get("f_slip") is not None:
            # Already in price P&L. Only used for a comparable friction diagnostic.
            result[name]["slippage"] = s.pop("f_slip")
    return result


def confirmed_retirement(rules, k, listing, ts):
    r = rules.get(k)
    if not r or r["id"] != listing:
        raise Incomplete(f"Unverified listing {k}")
    if r["end"] <= ts and r["status"] in ("SETTLING", "CLOSE", "DELIVERED", "CLOSED", "DELIVERING"):
        return True
    if r["status"] != "TRADING" or r["end"] <= ts:
        raise Incomplete(f"Suspended or ambiguous contract {k}")
    return False


def retire(s, rules, ts):
    events = []
    for name, b in s["books"].items():
        for k in sorted(list(b["qty"])):
            ident = b["listing"][k]
            if not confirmed_retirement(rules, k, ident, ts):
                continue
            px = s["closed"].get(k)
            if not px:
                raise Incomplete("Missing terminal mark")
            u = b["qty"][k]
            e = trade(b, k, -u, px, abs(u * px) * 0.05, rules[k]["step"], ident, ts, "terminal")
            events.append((name, e))
    return events


def apply_rates(s, ts, rates, due):
    missing = due - {k for (k, t) in rates if t == ts}
    if missing:
        raise Incomplete("Funding not yet settled " + ",".join(sorted(missing)[:4]))
    s["credits"] = {}
    s["expected"] = {k: t for k, t in s["expected"].items() if t > ts}
    return post_rates(s, ts, rates)


def post_rates(s, ts, rates):
    events = []
    for name, b in s["books"].items():
        credit = 0.0
        for k in sorted(b["qty"]):
            if (k, ts) in rates:
                r = rates[k, ts]
                e = funding(b, k, r["rate"], r["price"], ts)
                events.append((name, e))
                credit += max(0.0, e["cashflow"])
        s["credits"][name] = s["credits"].get(name, 0.0) + credit
    return events


async def confirm_rates(db, api, s, ts):
    """Check the closed hour against the actual inventory at its opening.

    Pending trades have not yet been applied. Unannounced settlements can be
    booked once without changing committed intents. A correction to an already
    used amount is a reconciliation incident, never an in-place history edit.
    """
    symbols = held(s)
    if not symbols:
        return [], []
    known = {
        (r["symbol"], ts): r
        for _, _, rows in db.recent("rates", ts, ts)
        for r in rows
        if r["symbol"] in symbols
    }
    complete = await api.rates(ts, ts + HOUR, symbols)
    for key, r in known.items():
        new = complete.get(key)
        if not new or (new["rate"], new["price"]) != (r["rate"], r["price"]):
            raise Incomplete(f"Funding history changed {key[0]} {ts}")
    late = {k: r for k, r in complete.items() if k not in known}
    s["rate_checked"] = ts
    s["late_rates"] = s.get("late_rates", 0) + len(late)
    return post_rates(s, ts, late), list(late.values())


def finalize(s, previous, candles, ranges, child_fills=None):
    """Finish only previously committed orders. Rejected and partial rows are retained."""
    fills, events, risks = {}, [], {}
    close = {k: r["close"] for k, r in ranges.items()}
    low = {k: min(r["low"], r["close"]) for k, r in ranges.items()}
    high = {k: max(r["high"], r["close"]) for k, r in ranges.items()}
    for name, b in s["books"].items():
        done = []
        batch = s["pending"].get(name, [])
        records = []
        for o in batch:
            k = o["symbol"]
            bar = candles.get(k, {})
            if not o["reason"] and k not in candles:
                raise Incomplete(f"Hour not reconciled {k}")
            metadata = {}
            spent = s["work"]["spent"][name]
            price = bar.get("price")
            if name == bookfill.F and o.get("model") == bookfill.MODEL:
                parts = (child_fills or {}).get(k, [])
                ev, reason = bookfill.settle_book(b, o, parts, previous, spent)
                price = ev["price"] if ev else None
                s["f_slip"] = s.get("f_slip", 0.0) + sum(x.get("slip_cash", 0.0) for x in parts)
                metadata = dict(model=bookfill.MODEL, children=parts, vwap=bar.get("price"))
            else:
                ev, reason = settle(b, o, price or 0.0, bar.get("size", 0.0), previous, spent)
            if ev:
                events.append((name, ev))
                done.append(ev)
            units = ev["units"] if ev else 0.0
            records.append(
                dict(
                    symbol=k,
                    ask=o["diff"],
                    committed=o["delta"],
                    qty=units,
                    ref=o["ref"],
                    price=price,
                    **metadata,
                    fee=ev["fee"] if ev else 0.0,
                    reason=reason,
                    missed=abs(o["diff"] - units) * o["ref"],
                )
            )
        if batch:
            fills[name] = records
        r = stress(b, low, high, done, s["credits"].get(name, 0.0))
        val = snapshot(b, close)
        if r["room5"] <= 0 or val["nav"] <= 0:
            b["stopped"] = True
        risks[name] = dict(nav=val["nav"], **r)
    s["closed"] = close
    s["pending"] = {}
    return events, fills, risks


def schedule(s, t, sig, last, rules, opens):
    if sig["day"] != t - 2 * DAY or last["day"] != t - DAY:
        raise Incomplete("Signal date mismatch")
    allocation = bookfill.allocation(t, sig["targets"])
    goals, excluded = {}, set()
    allowed = active(rules, t)
    for name, b in s["books"].items():
        valid = {}
        for k, w in allocation["targets"][name].items():
            if k in allowed and sig["listings"].get(k) == allowed[k]["id"] and k in opens:
                valid[k] = w
            else:
                excluded.add(k)
        goals[name] = target(b, valid, opens)
    keys = sorted(opens)
    s["work"] = dict(
        day=t,
        desired=goals,
        f_model=allocation.get("f_model"),
        opens=opens,
        rules={k: rules[k] for k in keys},
        adv={k: last["adv"].get(k, 0.0) for k in keys},
        spent={name: {} for name in BOOKS},
        cut=False,
        add=False,
        ok=True,
    )
    return dict(
        signal=sig["day"],
        day=t,
        eligible=sig["eligible"],
        hot=sig["hot"],
        pools={k: len(v) for k, v in sig["groups"].items()},
        btc_vol=sig.get("btc_vol"),
        excluded=sorted(excluded),
        strong=sig["strong"],
        strength=sig["strength"],
        prior=sig["prior"],
        **allocation,
        opens=opens,
        units=goals,
    )


def commit_window(s, side, rules, now):
    w = s["work"]
    batch = {}
    for name, b in s["books"].items():
        plans = orders(
            name, b, w["desired"][name], w["opens"], w["adv"], w["rules"], w["spent"][name], side
        )
        if name == bookfill.F and w.get("f_model") == bookfill.MODEL:
            w["f_cash"] = b["cash"]
            for order in plans:
                bookfill.tag_order(order)
        for o in plans:
            k = o["symbol"]
            rule = rules.get(k)
            if (
                not rule
                or rule["status"] != "TRADING"
                or rule["id"] != o["listing"]
                or (rule["end"] < hourly(now) + HOUR)
                or rule != w["rules"][k]
            ):
                o.update(reason="contract", delta=0.0)
            if side == "add" and b["stopped"]:
                o.update(reason="risk_stop", delta=0.0)
        batch[name] = plans
    w[side] = True
    s["pending"] = batch
    return batch


def remember_due(s, prices, t):
    for k in held(s) | requested(s):
        if k not in prices:
            raise Incomplete(f"Stale contract {k}")
        due = prices[k]["next"]
        if due > t:
            s["expected"][k] = min(s["expected"].get(k, due), due)


class Engine:
    def __init__(self, store, api, state, market):
        self.db = store
        self.api = api
        self.state = state
        self.market = market

    async def warm(self, rules):
        now = self.api.now()
        end = daily(now) - DAY
        if self.market["asof"] < end:
            # NEVER overrun the market state needed by the next unapplied T.
            if self.state["next"]:
                end = min(end, daily(self.state["next"]) - DAY)
            while self.market["asof"] < end:
                st = deepcopy(self.market)
                rows = await refresh(self.api, st, rules, min(end, st["asof"] + 7 * DAY))
                with self.db.atomic():
                    for ts, pins in rows:
                        self.db.add("market", ts, pins, now=self.api.now())
                    self.db.save(self.state, st)
                self.market = st
        if not self.state["start"]:
            now = self.api.now()
            start = daily(now) + (0 if now % DAY < READY_BY else DAY)
            s = deepcopy(self.state)
            s.update(start=start, next=start)
            with self.db.atomic():
                self.db.save(s, self.market)
                self.db.notify(
                    "armed", f"六账已就绪 · {daystr(start)} UTC 同步空仓起跑，每账 1,000 USDT", now
                )
            self.state = s
        sig = self.market["recent"][-1]
        with self.db.atomic():
            self.db.show(
                "upcoming",
                dict(
                    day=sig["day"] + 2 * DAY,
                    signal=sig["day"],
                    **bookfill.allocation(sig["day"] + 2 * DAY, sig["targets"]),
                    strong=sig["strong"],
                    strength=sig["strength"],
                    prior=sig["prior"],
                    eligible=sig["eligible"],
                    hot=sig["hot"],
                    pools={k: len(v) for k, v in sig["groups"].items()},
                ),
                self.api.now(),
            )

    async def step(self, rules, prices):
        """One ordered transition. A crash either commits all of it or none of it."""
        t = self.state["next"]
        if not t or self.api.now() < t + SETTLE_LAG:
            return False
        s = deepcopy(self.state)
        h = (t % DAY) // HOUR
        day = daily(t)
        events, records, notices = [], [], []
        previous = t - HOUR
        late = []
        if t > s["start"]:
            delayed, late = await confirm_rates(self.db, self.api, s, previous)
            events.extend(delayed)
            bars = await self.api.candles(requested(s), previous)
            ranges = await self.api.ranges(held(s) | requested(s), previous)
            if ranges or bars:
                marks = {k: [r["low"], r["high"], r["close"]] for k, r in ranges.items()}
                records.append(("hour_input", previous, dict(bars=bars, marks=marks, late=late)))
            parts = bookfill.replay_window(self.db, s, previous)
            dealt, fills, risks = finalize(s, previous, bars, ranges, parts)
            if s["work"].get("f_model") == bookfill.MODEL and h in (2, 3):
                n = sum("book_gap" in piece["missed"] for rows in parts.values() for piece in rows)
                notices.append(
                    (
                        f"depth-gap-F-{h - 1}",
                        bool(n),
                        f"F · UTC {h - 1:02d} 时盘口或风险标记缺测 {n} 笔子单，未补成交",
                        "orange",
                    )
                )
            events.extend(dealt)
            if fills:
                records.append(("fills", previous, fills))
            records.append(("hour", previous, risks))
            for name, r in risks.items():
                label = BOOKS[name][0]
                notices.append(
                    (
                        "stop-" + name,
                        s["books"][name]["stopped"],
                        f"{label} 保证金压力触及红线，冻结新增风险",
                        "red",
                    )
                )
                notices.append(
                    ("bound-" + name, r["room10"] <= 0, f"{label} 小时内 10% 维持保证金压力", "red")
                )
            if h == 0:
                records.append(("daily", previous - HOUR * 23, ledger_day(s, s["closed"])))
        retirements = retire(s, rules, t)
        events.extend(retirements)
        due = {k for k in held(s) if s["expected"].get(k) == t}
        if h % 8 == 0:
            due.add("BTCUSDT")
        rates = await self.api.rates(t, t + HOUR, held(s) | due) if held(s) or due else {}
        events.extend(apply_rates(s, t, rates, due))
        if rates:
            records.append(("rates", t, list(rates.values())))
        if h == 0:
            await self.warm(rules)
            sig, last = self.market["recent"]
            if self.api.now() - t < READY_BY:
                allowed = active(rules, t)
                keys = set().union(*sig["targets"].values()) & allowed.keys()
                opens = await self.api.opens(keys | held(s), t)
                decision = schedule(s, t, sig, last, rules, opens)
                records.append(("decision", t, decision))
                records.append(("origin", t, {k: sig[k] for k in ("groups", "closes", "listings")}))
            if self.api.now() - t >= READY_BY:
                records = [r for r in records if r[0] not in ("decision", "origin")]
                s["work"] = dict(day=t, ok=False)
        if h in (1, 2):
            side = "cut" if h == 1 else "add"
            w = s["work"]
            now = self.api.now()
            ok = (
                w.get("day") == day
                and w.get("ok", False)
                and (h == 1 or w["cut"])
                and now - t <= OPEN_GRACE
            )
            if ok:
                candidates = set(w["opens"])
                fresh = await self.api.prices(rules)
                safe = {k for k, r in active(rules, now).items() if r["end"] >= t + HOUR}
                if (candidates & safe) - fresh.keys():
                    raise Incomplete("Missing mark before execution")
                prices = fresh
                ok = self.api.now() - t <= OPEN_GRACE
            if ok:
                intents = commit_window(s, side, rules, self.api.now())
                records.append(("intent", t, intents))
            else:
                w["ok"] = False
                s["gaps"] += 1
            records.append(
                ("summary", t, dict(side=side, committed=ok, delay=round(self.api.now() - t, 3)))
            )
            notices.append(("missed-" + side, not ok, f"UTC {h:02d} 调仓窗口完整性检查", "red"))
        if h == 3 and s["work"].get("add"):
            s["cycles"] += 1
        now = self.api.now()
        if hourly(now) == t:
            if any(now - prices.get(k, {}).get("ts", 0) > 30 for k in held(s) | requested(s)):
                prices = await self.api.prices(rules)
            remember_due(s, prices, t)
        s["next"], s["last_ts"] = t + HOUR, t
        with self.db.atomic():
            for name, event in events:
                self.db.append(name, event)
            for kind, slot, data in records:
                self.db.add(kind, slot, data, now=now)
            for key, alarm, detail, level in notices:
                self.db.issue(key, alarm, detail, now, level)
            if late:
                symbols = ", ".join(sorted(r["symbol"] for r in late))
                self.db.notify(
                    f"delayed-{previous}", f"🟠 上一整点资金费迟到，已按原持仓补记 · {symbols}", now
                )
            for name, event in retirements:
                self.db.notify(
                    f"terminal-{name}-{t}-{event['symbol']}",
                    f"{name} · {event['symbol']} 终止，已按末次标记价及 5% 惩罚结算",
                    now,
                )
            self.db.save(s)
            if h == 3:
                s.update(checked=self.db.verify(s), last_check=int(now))
                self.db.save(s)
        self.state = s
        return True
