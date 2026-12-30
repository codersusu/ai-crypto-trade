"""Common-account, common-clock comparison with the earlier NY_ORB rule."""

from dataclasses import replace
from itertools import product
from math import factorial
import numpy as np
import pandas as pd
from common import T, csv
from opportunities import within, WINDOWS
from performance import decisions
from sim import BASE, Market, Plan, stats, run
from baselines import orders
from legacy_signals import eligible

VINTAGE = replace(BASE, budget=0.25, friction=1.0)
DIMS = ["logic", "shorts", "calendar", "budget", "cost_level", "hours"]
SPANS = ["all", "early", "test", "test_early", "late", "published"]
PUB = ("2025-04-23", "2026-12-01")


def span(name):
    return PUB if name == "published" else WINDOWS[name]


def orbs(x, shorts=False, holidays=False, slot=False, pick="BTC", asset=None):
    k = x
    if not holidays:
        k = k[k.xnys]
    if not shorts:
        k = k[k.side == 1]
    if slot:
        k = k[k.clock == 0]
    if asset:
        k = k[k.asset == asset]
    if pick == "strong":
        k = k.sort_values(["t", "strength", "asset"], ascending=[True, False, True])
    elif pick == "same":
        k = k[k.asset == k.winner]
    elif pick != "BTC":
        raise KeyError(pick)
    return k.drop_duplicates("date", keep="first")


def duration(m, r, case, maxhold=240):
    """Stop/target trigger is known at minute close. Execute one full minute later."""
    b = m.bars[r.asset]
    entry = r.t + case.delay
    price = b["o"][entry] * (1 + r.side * case.friction * 0.0001)
    target = price + 1.5 * (price - r.stop)
    if r.side * (price - r.stop) <= 0:
        return case.delay + 1, "gap"
    h = b["h"][entry : entry + maxhold]
    low = b["l"][entry : entry + maxhold]
    touched = (low <= r.stop) if r.side == 1 else (h >= r.stop)
    gain = (h >= target) if r.side == 1 else (low <= target)
    hit = np.flatnonzero(touched | gain)
    if not len(hit) or case.delay + hit[0] + 1 >= maxhold:
        return maxhold, "time"
    return int(case.delay + hit[0] + 1), "stop" if touched[hit[0]] else "target"


def orb_orders(m, z, hold=4, case=BASE, barrier=False):
    a = []
    for r in z.itertuples():
        length = duration(m, r, case)[0] if barrier else hold * 60
        a.append(
            Plan(r.date, r.asset, int(r.side), int(r.t), int(length), float(r.ref))
        )
    return a


def setup(m):
    base = eligible()
    m2 = decisions()
    z = base.merge(
        m2[["date", "accept", "dual", "F"]],
        on="date",
        how="left",
        validate="one_to_one",
    )
    x = pd.read_csv(T / "legacy_signals.csv.gz", float_precision="round_trip")
    x = x.merge(
        base[["date", "BTC_ret", "ETH_ret", "asset"]].rename(
            columns={"asset": "winner"}
        ),
        on="date",
        validate="many_to_one",
    )
    x["strength"] = np.abs(np.where(x.asset == "BTC", x.BTC_ret, x.ETH_ret))
    return z, x


def momentum(z, shorts=True, holidays=True, asset=None, threshold=0.006):
    k = z.copy()
    if asset:
        k["asset"] = asset
        k["r"] = k[asset + "_ret"]
        k["side"] = np.sign(k.r).astype(int)
        k["price"] = k[asset + "_close"]
    k = k[k.BTC_valid & k.ETH_valid & (abs(k.r) >= threshold) & (k.side != 0)]
    if not holidays:
        k = k[k.xnys]
    if not shorts:
        k = k[k.side == 1]
    return k


def ladders(m, opening, breakout):
    d = opening
    o = breakout
    original = orbs(o)
    oct = orbs(o, slot=True)
    opt = orbs(o, slot=True, pick="strong")
    weekdays = orbs(o, slot=True, pick="strong", holidays=True)
    raw = momentum(d)
    terms = [
        ("01_range_risk", orb_orders(m, original, case=VINTAGE, barrier=True), VINTAGE),
        ("02_time4", orb_orders(m, original), VINTAGE),
        ("03_fee8", orb_orders(m, original), replace(VINTAGE, friction=3.0)),
        ("04_size60", orb_orders(m, original), BASE),
        ("05_weekdays", orb_orders(m, orbs(o, holidays=True)), BASE),
        ("06_first_slot", orb_orders(m, orbs(o, holidays=True, slot=True)), BASE),
        ("07_pick", orb_orders(m, weekdays), BASE),
        ("08_mom_long", orders(raw[raw.side == 1], "raw_4"), BASE),
        ("09_both", orders(raw, "raw_4"), BASE),
        ("10_hold8", orders(raw, "raw_8"), BASE),
        ("11_M2", orders(raw, "M2_8"), BASE),
        ("12_dual", orders(raw, "M2_dual"), BASE),
        ("13_F", orders(raw, "M2_F"), BASE),
    ]
    other = [
        ("start", orb_orders(m, original), VINTAGE),
        ("slot", orb_orders(m, oct), VINTAGE),
        ("choice", orb_orders(m, opt), VINTAGE),
        ("shorts", orb_orders(m, orbs(o, True, slot=True, pick="strong")), VINTAGE),
        ("momentum", orders(raw[raw.xnys], "raw_4"), VINTAGE),
        ("calendar", orders(raw, "raw_4"), VINTAGE),
        ("hours", orders(raw, "raw_8"), VINTAGE),
        ("budget", orders(raw, "raw_8"), replace(BASE, friction=1.0)),
        ("friction", orders(raw, "raw_8"), BASE),
    ]
    return [("forward", terms), ("reverse", other)]


def matched(m, d, o):
    """Same dates eligible, same execution, same 10:00 clock and selection.
    The second panel asks how conditioning on a trigger changes inclusion.
    """
    for asset in ["BTC", "ETH", "picked"]:
        selector = None if asset == "picked" else asset
        for direction in ["long", "short", "both"]:
            orb = orbs(
                o, True, True, True, "same" if selector is None else "BTC", selector
            )
            mom = momentum(d, asset=selector)
            if direction != "both":
                sign = 1 if direction == "long" else -1
                orb = orb[orb.side == sign]
                mom = mom[mom.side == sign]
            for hold in [4, 8]:
                orb_p = orb_orders(m, orb, hold)
                mom_p = orders(mom, str(hold))
                for clock, ps in [("orb", orb_p), ("momentum", mom_p)]:
                    yield asset, direction, hold, clock, ps
                if selector is None and direction == "both":
                    old = {p.date: p for p in orb_p}
                    new = {p.date: p for p in mom_p}
                    common = old.keys() & new.keys()
                    for name, ps in [
                        ("only_orb", [p for p in orb_p if p.date not in common]),
                        ("only_mom", [p for p in mom_p if p.date not in common]),
                        (
                            "same",
                            [
                                p
                                for p in mom_p
                                if p.date in common and old[p.date].side == p.side
                            ],
                        ),
                        (
                            "opposite",
                            [
                                p
                                for p in mom_p
                                if p.date in common and old[p.date].side != p.side
                            ],
                        ),
                    ]:
                        yield asset, direction, hold, name, ps


def factorial_panel(m, d, o):
    rows = []
    shap = []
    for period in SPANS:
        dates = span(period)
        a, b = d[within(d, dates)], o[within(o, dates)]
        result = {}
        for flags in product([0, 1], repeat=len(DIMS)):
            logic, shorts, calendar, budget, friction, hours = flags
            c = replace(
                BASE, budget=0.6 if budget else 0.25, friction=3.0 if friction else 1.0
            )
            length = 8 if hours else 4
            if logic:
                plans = orders(momentum(a, shorts, calendar), str(length))
            else:
                plans = orb_orders(m, orbs(b, shorts, calendar, True, "strong"), length)
            x, _ = run(m, plans, c)
            summary = stats(x, dates)
            result[flags] = summary["net"]
            rows.append(
                dict(period=period, **dict(zip(DIMS, flags, strict=True)), **summary)
            )
        n = len(DIMS)
        base = result[(0,) * n]
        full = result[(1,) * n]
        diffs = []
        for j, key in enumerate(DIMS):
            amount = 0.0
            moves = []
            for flags, value in result.items():
                if flags[j]:
                    continue
                k = sum(flags)
                new = list(flags)
                new[j] = 1
                gain = result[tuple(new)] - value
                amount += factorial(k) * factorial(n - 1 - k) / factorial(n) * gain
                moves.append(gain)
            diffs.append(amount)
            shap.append(
                dict(
                    period=period,
                    component=key,
                    base=base,
                    full=full,
                    contribution=amount,
                    min_move=min(moves),
                    max_move=max(moves),
                )
            )
        assert np.isclose(sum(diffs), full - base)
        print(
            "factors",
            period,
            round(base, 2),
            round(full, 2),
            np.round(diffs, 2),
            flush=True,
        )
    csv(rows, "factorial.csv.gz")
    csv(shap, "shapley.csv")


def analyze():
    m = Market("gaps")
    z, x = setup(m)
    ladder = []
    pairs = []
    pnl = []
    for period in SPANS:
        dates = span(period)
        d = z[within(z, dates)]
        o = x[within(x, dates)]
        for order, levels in ladders(m, d, o):
            before = 0.0
            for name, plans, c in levels:
                if name[:2] in ("11", "12", "13") and period in ["all", "early"]:
                    continue
                r, _ = run(m, plans, c, risk=True)
                q = stats(r, dates)
                ladder.append(
                    dict(
                        period=period,
                        order=order,
                        name=name,
                        increment=q["net"] - before if before else np.nan,
                        **q,
                    )
                )
                before = q["net"]
        for asset, direction, h, rule, plans in matched(m, d, o):
            y, _ = run(m, plans, risk=True)
            pairs.append(
                dict(
                    period=period,
                    asset=asset,
                    subset=direction,
                    hold=h,
                    rule=rule,
                    **stats(y, dates),
                )
            )
            if (
                asset == "picked"
                and direction == "both"
                and rule in ["orb", "momentum"]
                and period in ["late", "test", "all", "test_early", "early"]
            ):
                pnl.append(y.assign(period=period, rule=rule, hold=h))
        print("clock", period, flush=True)
    csv(ladder, "ladder.csv")
    csv(pairs, "matched.csv.gz")
    csv(pd.concat(pnl), "matched_trades.csv.gz")
    factorial_panel(m, z, x)


if __name__ == "__main__":
    analyze()
