"""Deterministic cash ledger. All sizes are integer lots. Times are exchange ms."""

from __future__ import annotations

import math
from execution import BP, MODELS
from foundation import F, M, require, money


def initial():
    return {m: F["start_usdt"] for m in MODELS}


def funding_event(row):
    t = int(row["fundingTime"])
    rate = float(row["fundingRate"])
    require(math.isfinite(rate), "funding rate")
    return dict(time=t, mark=money(row["markPrice"]), rate=rate)


def effective(t, x):
    if x["model"] == "BOOK":
        return x["arrival"]
    # FLOW has a last print; the execution minute VWAP becomes known at its end.
    return x.get("last") or t + M - 1


def account(model, capital, ticket, legs, funds, until=None):
    """Expand a ledger from the sealed fills. Partial reductions attach to the open lot."""
    require(model in MODELS and capital >= 0, "invalid account")
    side = ticket["side"]
    step = ticket["info"]["step"]
    items = []
    missing = []
    for leg in legs:
        x = leg["orders"].get(model)
        if x is None:
            continue
        require(
            x["side"] == side * (1 if leg["opening"] else -1) and x["model"] == model,
            "wrong position side",
        )
        require(
            0 <= x["lots"] <= x["intent"] and abs(x["qty"] - step * x["lots"]) <= 1e-8,
            "fill size",
        )
        if x["status"] == "missing":
            missing.append(leg["t"])
        if x["lots"]:
            items.append(
                (effective(leg["t"], x), "open" if leg["opening"] else "reduce", x)
            )
    require(len({x["time"] for x in funds}) == len(funds), "duplicate funding")
    items.extend((x["time"], "funding", x) for x in funds)
    # A settlement at exactly the same timestamp applies to the preceding position.
    items.sort(key=lambda i: (i[0], i[1] != "funding"))
    cash = capital
    gross = commission = extra = financing = turnover = 0.0
    opened = left = 0
    price = None
    start = end = None
    moves = []
    for t, kind, x in items:
        if until is not None and t > until:
            break
        if kind == "funding":
            if not left:
                continue
            delta = -side * left * step * x["mark"] * x["rate"]
            financing += delta
        else:
            amount = money(x["price"]) * x["qty"]
            require(
                math.isclose(x["notional"], amount, rel_tol=1e-10), "notional mismatch"
            )
            require(
                math.isclose(x["paid"], x["commission"] + x["extra"], rel_tol=1e-10),
                "charge mismatch",
            )
            if kind == "open":
                require(not opened, "second entry")
                opened = left = x["lots"]
                price = x["price"]
                start = t
                gain = 0.0
            else:
                require(left and x["intent"] == left, "incorrect reduction")
                left -= x["lots"]
                gain = side * x["qty"] * (x["price"] - price)
                if not left:
                    end = t
            gross += gain
            turnover += amount
            commission += x["commission"]
            extra += x["extra"]
            delta = gain - x["paid"]
        cash += delta
        moves.append(dict(t=t, kind=kind, delta=delta, left=left, cash=cash))
    require(
        math.isclose(
            cash,
            capital + gross - commission - extra + financing,
            rel_tol=1e-11,
            abs_tol=1e-8,
        ),
        "balance identity",
    )
    return dict(
        model=model,
        capital=capital,
        opened=opened,
        entry_qty=opened * step,
        price=price,
        start=start,
        end=end,
        left=left,
        qty=left * step,
        side=side,
        gross=gross,
        commission=commission,
        extra=extra,
        funding=financing,
        turnover=turnover,
        cash=cash,
        moves=moves,
        missing=missing,
    )


def accounts(capital, ticket, legs, funds, until=None):
    return {m: account(m, capital[m], ticket, legs, funds, until) for m in MODELS}


def mark(account, price):
    level = money(price)
    quantity = account["qty"]
    exposure = quantity * level
    floating = (
        account["side"] * quantity * (level - account["price"]) if quantity else 0.0
    )
    friction = F["taker_bp"] + (
        0 if account["model"] == "BOOK" else F["extra_proxy_bp"]
    )
    nav = account["cash"] + floating
    net = nav - exposure * friction * BP
    margin = net / exposure if exposure else None
    return dict(
        exposure=exposure,
        pnl=floating,
        nav=nav,
        exit_estimate=nav - net,
        net=net,
        margin=margin,
        warn=margin is not None and margin < F["warning_margin"],
        halt=net <= 0 or (margin is not None and margin <= F["stop_margin"]),
        ruin=net <= 0,
    )


def states_at(trade, marks):
    """Reconstruct mark observations after each reduction and each settlement."""
    step = trade["entry_qty"] / trade["opened"] if trade["opened"] else 0.0
    i = 0
    current = dict(trade, cash=trade["capital"], qty=0.0)
    for t, price in marks:
        while i < len(trade["moves"]) and trade["moves"][i]["t"] <= t:
            x = trade["moves"][i]
            current.update(cash=x["cash"], qty=x["left"] * step)
            i += 1
        if current["qty"]:
            yield t, mark(current, price)


def risk_record(trade, marks):
    low = high = trade["capital"]
    worst = 0.0
    smallest = None
    count = 0
    warning = stop = ruin = None
    for t, snap in states_at(trade, marks):
        count += 1
        low = min(low, snap["net"])
        high = max(high, snap["net"])
        worst = max(worst, 1 - snap["net"] / high if high > 0 else 0)
        if smallest is None or snap["margin"] < smallest:
            smallest = snap["margin"]
        if snap["warn"] and warning is None:
            warning = t
        if snap["halt"] and stop is None:
            stop = t
        if snap["ruin"] and ruin is None:
            ruin = t
    for move in trade["moves"]:
        if move["cash"] <= 0 and move["left"] == 0:
            stop = stop or move["t"]
            ruin = ruin or move["t"]
    if not trade["left"]:
        worst = max(worst, 1 - trade["cash"] / high if high > 0 else 0)
        low = min(low, trade["cash"])
        high = max(high, trade["cash"])
    return dict(
        count=count,
        low=low,
        high=high,
        drawdown=worst,
        min_margin=smallest,
        warning=warning,
        stop=stop,
        ruin=ruin,
    )
