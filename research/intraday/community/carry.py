"""Independent paired spot/perpetual accounts. No borrowing or internal
collateral transfers with a position open. Covered risks marked every minute.
"""

from __future__ import annotations

import argparse
import math
from collections import defaultdict
import numpy as np
from carry_market import RULES, CASES, PERIODS, LOT, load, decision_map, expiry
from spot_fees import fee
from spot import save

STARTING = 1000.0


def fill(m, k, leg, amount, case, limit=None):
    """Signed actual asset change. A positive perp amount buys to cover."""
    if not amount:
        return None
    _, slip, charge, calendar = CASES[case]
    market = m.spot if leg == "spot" else m.perp
    raw = float(market[k, 0])
    if not (market[k, 5] > 0 and raw > 0):
        return None
    side = 1 if amount > 0 else -1
    px = raw * (1 + side * slip / 10000.0)
    if limit is not None and side * (px - limit) > 1e-10:
        return None
    qty = side * min(abs(amount), int(market[k, 5] * 0.01 / (px * LOT)))
    if not qty:
        return None
    charge_rate = (
        (fee(m.symbol, k, calendar) if leg == "spot" else 0.0005) if charge else 0.0
    )
    commission = abs(qty) * px * LOT * charge_rate
    return dict(
        minute=int(k),
        leg=leg,
        lots=qty,
        price=px,
        raw=raw,
        fee=commission,
        cost=qty * (px - raw) * LOT,
        cashflow=-qty * px * LOT - commission,
    )


def order_size(m, t, equity):
    i = t - 1
    if not m.valid[i]:
        return 0
    s = m.spot[i, 3]
    f = m.perp[i, 3]
    budget = min(0.25 * equity, 0.001 * m.spot[i, 5], 0.001 * m.perp[i, 5])
    lots = int(budget / (LOT * max(s, f)))
    if lots * LOT * s < 10 or lots * LOT * f < m.minimum[i]:
        return 0
    return lots


def orders(m, t, lots, rule, case, exit_info, end):
    wait = CASES[case][0]
    opening = t + wait
    sl = fl = None
    if rule.startswith("HB"):
        sl = m.spot[t - 1, 3] * 1.0005
        fl = m.perp[t - 1, 3] * 0.9995
    events = []
    a = fill(m, opening, "spot", lots, case, sl)
    b = fill(m, opening, "perp", -lots, case, fl)
    spot = a["lots"] if a else 0
    perp = -b["lots"] if b else 0
    for v in (a, b):
        if v:
            events.append(dict(action="open", **v))
    common = min(spot, perp)
    dust = False
    close = expiry(rule, t, opening, exit_info, wait, end)
    # A tiny spot imbalance cannot be sold separately. Flatten the pair
    # rather than silently rolling a dust order into profit.
    if common and spot > common and (spot - common) * LOT * m.spot[opening, 0] < 10:
        common = 0
    k = opening + 1 if spot != perp else close
    while spot or perp:
        if k >= end:
            raise RuntimeError(f"unclosed risk at {k} in {rule}")
        remaining = 0 if k >= close else common
        action = "repair" if k < close else "close"
        a = fill(m, k, "spot", -(spot - remaining), case)
        b = fill(m, k, "perp", perp - remaining, case)
        if a:
            if (spot - remaining) * LOT * a["price"] < 10 - 1e-7:
                dust = True
            spot += a["lots"]
            events.append(dict(action=action, **a))
        if b:
            perp -= b["lots"]
            events.append(dict(action=action, **b))
        assert spot >= remaining and perp >= remaining
        if remaining and spot == perp == common:
            k = close
        else:
            k += 1
    return events, dust


def reconcile(m, events, cash, nav, offset):
    """Reconstruct both wallets, funding debits, risk and complete equity.
    Settlement within a fill minute precedes that minute's orders.
    """
    t0 = events[0]["minute"]
    t1 = events[-1]["minute"]
    n = t1 - t0 + 1
    # columns: spot units, perpetual units, spot cash, futures cash flows
    x = np.zeros((n, 4))
    gross = defaultdict(float)
    raw = defaultdict(float)
    fees = defaultdict(float)
    paid = defaultdict(float)
    collisions = 0
    for ev in events:
        j = ev["minute"] - t0
        leg = ev["leg"]
        leg_id = int(leg == "perp")
        q = ev["lots"]
        x[j, leg_id] += q
        x[j, leg_id + 2] += ev["cashflow"]
        raw[leg] -= ev["raw"] * q * LOT
        gross[leg] -= ev["price"] * q * LOT
        fees[leg] += ev["fee"]
        if not j:
            paid[leg] += abs(q)
    x = x.cumsum(0)
    x[:, 0:2] *= LOT
    assert (x[:, 0] >= 0).all() and (x[:, 1] <= 0).all()
    assert not x[-1, :2].any()
    x[:, 2] += 0.35 * cash
    x[:, 3] += 0.65 * cash
    assert x[:, 2].min() >= -1e-7
    a, b = m.paid.searchsorted([t0 + 1, t1 + 1])
    j = m.paid[a:b] - t0
    coupons = np.zeros(n)
    coupons[j] = -x[j - 1, 1] * m.payment[a:b]
    if len(j):
        collisions = int(np.isin(j, [v["minute"] - t0 for v in events]).sum())
    x[:, 3] += coupons.cumsum()
    sl = slice(t0, t1 + 1)
    spot = x[:, 0]
    fut = x[:, 1]
    sp = x[:, 2] + spot * m.spot_mark[sl]
    fp = x[:, 3] + fut * m.futures_mark[sl]
    notional = -fut * m.futures_high[sl]
    collateral = x[:, 3] - notional
    ratio = np.divide(collateral, notional, where=notional > 0, out=np.full(n, np.inf))
    worst = x[:, 2] + spot * m.spot_low[sl] + collateral
    net = x[-1, 2] + x[-1, 3] - cash
    funding = coupons.sum()
    impact = sum(v["cost"] for v in events)
    assert abs(net - sum(gross.values()) - funding + sum(fees.values())) < 1e-7
    assert abs(net - sum(raw.values()) - funding + sum(fees.values()) + impact) < 1e-7
    path = sp + fp
    assert np.isfinite(path).all() and np.isfinite(worst).all()
    assert abs(path[-1] - cash - net) < 1e-7
    nav[t0 - offset : t1 - offset + 1] = path
    high = np.maximum.accumulate(np.r_[cash, path])[:-1]
    # The latest complete close (or cash) is the peak before this bar.
    stress = float(max(0, (1 - worst / high).max()))
    return dict(
        entry=t0,
        exit=t1,
        minutes=t1 - t0,
        spot=paid["spot"],
        perp=paid["perp"],
        mismatched=int(np.count_nonzero(np.abs(fut + spot) > 1e-10)),
        gross_spot=raw["spot"],
        gross_perp=raw["perp"],
        fee_spot=fees["spot"],
        fee_perp=fees["perp"],
        impact=impact,
        funding=funding,
        coupons=int(np.count_nonzero(x[j - 1, 1])),
        collisions=collisions,
        net=net,
        cash=cash + net,
        stress_trade=stress,
        low=float(worst.min()),
        reserve=ratio.min(),
        missing=int(m.missing[sl].sum()),
        fills=len(events),
    )


def replay(m, signals, period, rule, case, bounds=None):
    start, stop = PERIODS[period] if bounds is None else bounds
    assert (stop - start) % 1440 == 0
    dates, exits = signals[rule]
    nav = np.empty(stop - start)
    cash = peak = STARTING
    cursor = start
    wait = CASES[case][0]
    rec = []
    ledger = []
    seen = skipped = missed = blocked = 0
    min_ratio = np.inf
    stress = 0.0
    invalid = 0
    can = start
    for d in dates:
        t = int(d)
        if t < start or t + wait >= stop - 10:
            continue
        seen += 1
        if t < can:
            blocked += 1
            continue
        q = order_size(m, t, cash)
        if not q:
            skipped += 1
            continue
        ev, dust = orders(m, t, q, rule, case, exits, stop)
        if not ev:
            missed += 1
            can = t + wait + 1
            continue
        tag = dict(trade=len(rec), decision=t, desired=q)
        entry = ev[0]["minute"]
        assert entry >= cursor and entry >= t + wait
        nav[cursor - start : entry - start] = cash
        ticket = reconcile(m, ev, cash, nav, start)
        cursor = ticket["exit"] + 1
        # Combine drawdown from previous tickets with within-trade stress.
        stress = max(stress, ticket["stress_trade"], 1 - ticket["low"] / peak)
        peak = max(peak, nav[entry - start : cursor - start].max())
        min_ratio = min(min_ratio, ticket["reserve"])
        rec.append(dict(**tag, **ticket, dust=int(dust)))
        ledger.extend(dict(**tag, **v) for v in ev)
        cash = ticket["cash"]
        invalid += int(dust)
        if min_ratio <= 0.05 or cash <= 0:
            raise RuntimeError(
                f"Uncertifiable margin event: {period} {rule} {case} {m.symbol} {ticket}"
            )
        can = ticket["exit"] + (2 if rule.startswith("HB") else 1)
    nav[cursor - start :] = cash
    assert abs(cash - STARTING - sum(r["net"] for r in rec)) < 1e-6
    running = np.maximum.accumulate(np.r_[STARTING, nav])[1:]
    dd = (1 - nav / running).max()
    days = (stop - start) // 1440
    span = np.array([r["minutes"] for r in rec])

    def add(key):
        return sum(r[key] for r in rec)

    result = dict(
        days=days,
        signals=seen,
        blocked=blocked,
        skipped=skipped,
        empty=missed,
        entered=len(rec),
        paired=sum(min(r["spot"], r["perp"]) > 0 for r in rec),
        unequal=sum(r["spot"] != r["perp"] for r in rec),
        unmatched_minutes=add("mismatched"),
        full=sum(r["spot"] == r["perp"] == r["desired"] for r in rec),
        fills=add("fills"),
        total_minutes=add("minutes"),
        median_min=np.median(span) if len(span) else None,
        gross_spot=add("gross_spot"),
        gross_perp=add("gross_perp"),
        funding=add("funding"),
        coupons=add("coupons"),
        collisions=add("collisions"),
        fee_spot=add("fee_spot"),
        fee_perp=add("fee_perp"),
        impact=add("impact"),
        cash=cash,
        cagr=math.expm1(math.log(cash / STARTING) * 365 / days),
        dd=dd,
        stress=max(dd, stress),
        margin=min_ratio if np.isfinite(min_ratio) else None,
        missing=add("missing"),
        invalid=invalid,
    )
    assert seen == blocked + skipped + missed + len(rec)
    return result, rec, ledger, nav[1439::1440].copy()


def run():
    totals = []
    tickets = []
    logs = []
    daily = []
    for symbol in ("BTCUSDT", "ETHUSDT"):
        market = load(symbol)
        descriptions = decision_map(market)
        for period, (start, stop) in PERIODS.items():
            for case in CASES:
                for rule in RULES:
                    tag = dict(symbol=symbol, period=period, rule=rule, case=case)
                    result, rec, ev, curve = replay(
                        market, descriptions, period, rule, case
                    )
                    totals.append(dict(**tag, **result))
                    tickets.extend(dict(**tag, **r) for r in rec)
                    logs.extend(dict(**tag, **r) for r in ev)
                    if case == "standard":
                        daily.extend(
                            dict(**tag, day=start // 1440 + i, nav=v)
                            for i, v in enumerate(curve)
                        )
            print(symbol, period, "reconciled", flush=True)
        del market
    for name, obj in [
        ("accounts.csv", totals),
        ("tickets.csv.gz", tickets),
        ("fills.csv.gz", logs),
        ("daily.csv.gz", daily),
    ]:
        save(obj, "carry_" + name)


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    run()
