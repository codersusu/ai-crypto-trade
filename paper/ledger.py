"""One position per contract per account. UTC execution phases match R12.

cash is a signed notional offset, not a withdrawable futures balance.
cash + sum(units * mark) = initial + realized + unrealized + funding - costs.
"""

from math import copysign, floor, fsum, isfinite, sqrt

from . import BANK, BOOKS


class Incomplete(Exception):
    """Stop advancing through an unobserved, duplicated or inconsistent input."""


def book():
    return dict(
        cash=BANK,
        qty={},
        cost={},
        listing={},
        realized=0.0,
        fees=0.0,
        funding=0.0,
        terminal=0.0,
        trades=0,
        peak=BANK,
        last_nav=BANK,
        low=0.0,
        stopped=False,
    )


def value(b, marks):
    equity = b["cash"]
    gross = 0.0
    for k in sorted(b["qty"]):
        p = marks.get(k)
        if p is None or not isfinite(p) or p <= 0:
            raise Incomplete(f"Missing valuation {k}")
        v = b["qty"][k] * p
        equity += v
        gross += abs(v)
    return equity, gross


def snapshot(b, marks):
    nav, gross = value(b, marks)
    pos = {}
    for k, u in b["qty"].items():
        px = marks[k]
        pos[k] = dict(qty=u, price=px, cost=b["cost"][k], value=u * px, pnl=u * (px - b["cost"][k]))
    unreal = fsum(o["pnl"] for o in pos.values())
    check = BANK + b["realized"] + unreal + b["funding"] - b["fees"] - b["terminal"]
    if not isfinite(check) or abs(nav - check) > max(1e-7, 1e-10 * abs(nav)):
        raise Incomplete("Ledger invariant failed")
    long = fsum(o["value"] for o in pos.values() if o["qty"] > 0)
    return dict(
        nav=nav,
        gross=gross,
        long=long,
        short=gross - long,
        pos=pos,
        drawdown=min(0.0, nav / b["peak"] - 1),
        gain=nav / BANK - 1,
        unreal=unreal,
        **{
            k: b[k]
            for k in (
                "funding",
                "fees",
                "terminal",
                "realized",
                "trades",
                "peak",
                "last_nav",
                "low",
                "stopped",
            )
        },
    )


def funding(b, symbol, rate, settle, ts):
    if not isfinite(rate) or not isfinite(settle) or settle <= 0:
        raise Incomplete("Invalid settlement")
    u = b["qty"][symbol]
    amount = -u * (rate * settle)
    b["cash"] += amount
    b["funding"] += amount
    return dict(
        kind="fund",
        ts=ts,
        symbol=symbol,
        units=u,
        price=settle,
        rate=rate,
        cashflow=amount,
        listing=b["listing"][symbol],
    )


def trade(b, k, units, price, fee, step, listing, ts, kind):
    old = b["qty"].get(k, 0.0)
    new = old + units
    if not all(isfinite(x) for x in (old, units, price, fee, step)) or (
        price <= 0 or fee < 0 or not units or step <= 0 or b["listing"].get(k, listing) != listing
    ):
        raise Incomplete(f"Invalid booking {k}")
    if abs(new) < step * 1e-6:
        new = 0.0
    if (
        new * old < 0
        or (kind in ("cut", "terminal") and abs(new) >= abs(old))
        or (kind == "add" and abs(new) <= abs(old))
        or kind not in ("add", "cut", "terminal")
    ):
        raise Incomplete("Invalid crossing")
    basis = b["cost"].get(k, price)
    realized = 0.0
    if old * units < 0:
        realized = -units * (price - basis)
        b["realized"] += realized
    else:
        basis = (old * basis + units * price) / new
    if new:
        b["qty"][k], b["cost"][k], b["listing"][k] = new, basis, listing
    else:
        for i in ("qty", "cost", "listing"):
            del b[i][k]
    cashflow = -units * price - fee
    b["cash"] += cashflow
    b["terminal" if kind == "terminal" else "fees"] += fee
    b["trades"] += 1
    return dict(
        kind=kind,
        ts=ts,
        symbol=k,
        units=units,
        price=price,
        fee=fee,
        before=old,
        after=new,
        step=step,
        listing=listing,
        cashflow=cashflow,
        realized=realized,
    )


def replay(b, e):
    """Replay financial events into an empty book without consuming cached balances."""
    k = e["symbol"]
    if e["kind"] == "fund":
        x = funding(b, k, e["rate"], e["price"], e["ts"])
    else:
        x = trade(b, k, e["units"], e["price"], e["fee"], e["step"], e["listing"], e["ts"], e["kind"])
    if x != e:
        raise Incomplete("Journal disagrees with reconstruction")


def target(b, weights, opens):
    nav, _ = value(b, opens)
    return {k: nav * w / opens[k] for k, w in weights.items() if k in opens and w}


def orders(name, b, desired, opens, adv, rules, spent, side):
    """No information about this hour's price, depth or volume may enter here."""
    cut = side == "cut"
    if side not in ("cut", "add"):
        raise ValueError(side)
    qty = b["qty"]
    wishes = {}
    for k in sorted(qty.keys() | desired.keys()):
        u, v = qty.get(k, 0.0), desired.get(k, 0.0)
        if (v - u) * u < 0:
            if cut:
                wishes[k] = v if v * u > 0 else 0.0
        elif not cut:
            wishes[k] = v
    nav, gross = value(b, opens)
    want = sum(abs(v - qty.get(k, 0.0)) * opens[k] for k, v in wishes.items())
    leverage = BOOKS[name][2]
    scale = (
        1.0
        if cut
        else min(
            1.0, max(0.0, nav - gross / leverage) / max(1e-9, want) / (1 / leverage + 0.0036 + 0.021)
        )
    )
    out = []
    for k, goal in wishes.items():
        ref = opens[k]
        u = qty.get(k, 0.0)
        diff = goal - u
        ask = abs(diff * ref)
        if abs(diff) < 1e-15 or ask < 1e-9:
            continue
        r = rules[k]
        step, maximum = r["step"], r["max"]
        threshold = max(r["min"], 5.0)
        daily = min(0.0002 * adv.get(k, 0.0), maximum * ref)
        room = max(0.0, daily - spent.get(k, 0.0))
        budget = min(ask * scale, room, maximum * ref)
        delta = copysign(floor(budget / ref / step + 1e-8) * step, diff)
        if cut and (abs(delta) > abs(u) or (not goal and budget >= ask)):
            delta = -u
        reason = None
        if not scale:
            reason = "collateral"
        elif not room:
            reason = "capacity"
        elif not delta or (not cut and abs(delta) + 1e-12 < r.get("min_qty", step)):
            reason = "lot"
        elif not cut and abs(delta) * ref < threshold - 1e-8:
            reason = "minimum"
        fee_rate = 0.0012 * (1 + min(1.0, 45 * sqrt(budget / max(1.0, adv.get(k, 0.0)))))
        out.append(
            dict(
                symbol=k,
                side=side,
                before=u,
                goal=goal,
                diff=diff,
                ref=ref,
                delta=delta if not reason else 0.0,
                reason=reason,
                scale=scale,
                budget=budget,
                threshold=threshold,
                step=step,
                listing=r["id"],
                min_qty=r.get("min_qty", step),
                fee_rate=fee_rate,
            )
        )
    return out


def settle(b, o, price, capacity, ts, spent):
    """Apply at most one hour's observed VWAP and volume to a committed intent."""
    k, step, delta = o["symbol"], o["step"], o["delta"]
    if b["qty"].get(k, 0.0) != o["before"]:
        raise Incomplete("Intent position mismatch")
    if o["reason"]:
        return None, o["reason"]
    if not isfinite(price) or price <= 0 or not isfinite(capacity) or capacity < 0:
        return None, "no_price"
    if 0.0001 * capacity < abs(delta):
        delta = copysign(floor(0.0001 * capacity / step + 1e-8) * step, delta)
    if not delta:
        return None, "hour_limit"
    if o["side"] == "add" and (
        abs(delta) * price < o["threshold"] - 1e-8 or abs(delta) + 1e-12 < o["min_qty"]
    ):
        return None, "minimum"
    fee = abs(delta) * price * o["fee_rate"]
    event = trade(b, k, delta, price, fee, step, o["listing"], ts, o["side"])
    spent[k] = spent.get(k, 0.0) + abs(delta) * o["ref"]
    reason = "filled"
    if abs(delta - o["diff"]) > step * 1e-6:
        if delta != o["delta"]:
            reason = "hour_limit"
        elif o["scale"] < 1:
            reason = "collateral"
        elif o["budget"] + 1e-8 < abs(o["diff"] * o["ref"]):
            reason = "capacity"
        else:
            reason = "rounded"
    return event, reason


def stress(b, low, high, events=(), credit=0.0):
    """Adverse pre/post fill envelope. Withhold positive funding, include all costs."""
    fills = {e["symbol"]: e for e in events}
    cash_before = b["cash"] - fsum(e["cashflow"] for e in fills.values())
    bound = cash_before - credit
    used = longs = 0.0
    shorts = {}
    for k in sorted(b["qty"].keys() | fills.keys()):
        new = b["qty"].get(k, 0.0)
        e = fills.get(k)
        old, change = (e["before"], e["cashflow"]) if e else (new, 0.0)
        if k not in low or k not in high or not (0 < low[k] <= high[k]):
            raise Incomplete(f"Missing mark envelope {k}")

        def risk(u, k=k):
            return u * (0.95 * low[k] if u > 0 else 1.05 * high[k])

        bound += min(risk(old), risk(new) + change)
        used += max(abs(old), abs(new)) * (low[k] if max(old, new) > 0 else high[k])
        if min(old, new) < 0:
            shorts[k] = -min(old, new) * 1.05 * high[k]
        longs += max(0.0, max(old, new) * 0.95 * low[k])
    top = sorted(shorts, key=shorts.get, reverse=True)
    total = fsum(shorts.values())
    one = shorts[top[0]] if top else 0.0
    two = fsum(shorts[k] for k in top[:2])
    return dict(
        room5=bound,
        room10=bound - 0.05 * used,
        single=bound - 5 * one,
        pair=bound - 5 * two,
        broad=bound - 2 * total,
        joint=bound - 0.5 * longs - total,
        extreme=bound - 11.31 * one,
        leader=top[0] if top else None,
    )
