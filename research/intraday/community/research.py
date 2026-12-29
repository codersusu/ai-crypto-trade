"""Run every predeclared rule and scenario. Failed accounting checks abort publication."""

from __future__ import annotations

import argparse
from datetime import date
import gc
import time
import numpy as np
import pandas as pd

from quotes import D0, D1, ANCHORS, CACHE
from public_data import T, HOLD_STOP
from market import load, csv, prefix_check
from recipes import SOURCE_DATES, published
from execution import CASES, DAY, grid, replay, WHY
from ledger import verify

V = (date(2024, 1, 1) - D0).days
L = (date(2025, 1, 1) - D0).days
N = (D1 - D0).days
RULES = tuple(SOURCE_DATES) + ("CLOCK", "HOLD")


def intervals(rule, n):
    if n > N:
        result = {"december": (N, n)}
        if rule in SOURCE_DATES and N < published(rule) < n:
            result["dec_published"] = (published(rule), n)
        return result
    events = {
        "whole": (0, n),
        "early": (0, min(V, n)),
        "validation": (V, min(L, n)),
        "late": (L, n),
    }
    if rule in SOURCE_DATES:
        events["published"] = (published(rule), n)
    return {p: (a, b) for p, (a, b) in events.items() if b > a}


def ratio(x, y):
    return x / y if y else np.nan


def qu(a, q):
    return float(np.quantile(a, q)) if len(a) else np.nan


def stat(d, r):
    n = len(d)
    cash = d.nav.iloc[-1]
    previous = np.r_[1000, d.nav]
    daily = previous[1:] / previous[:-1] - 1
    high = np.maximum.accumulate(previous)
    price, turn, fees, impact = (
        d.gross.sum(),
        d.turnover.sum(),
        d.fee.sum(),
        d.cost.sum(),
    )
    pay, inc = d.paid.sum(), d.received.sum()
    pre_cost = price - pay + inc
    assert abs(cash - 1000 - (pre_cost - fees - impact)) < 1e-6
    hours = (r.exit - r.entry) / 3600
    net = r.after - r.before
    sec = d.exposed_seconds.sum()
    assert abs(sec - ((hours * 3600).sum() + len(r))) < 0.01
    cagr = np.expm1(np.log(cash / 1000) * 365 / n) if n >= 365 else np.nan
    return dict(
        start=str(D0 + d.index[0] * date.resolution),
        stop=str(D0 + (d.index[-1] + 1) * date.resolution),
        days=n,
        final=cash,
        total=cash / 1000 - 1,
        cagr=cagr,
        gap50=0.50 - cagr,
        gap100=1 - cagr,
        drawdown=np.max(1 - previous / high),
        stress=d.stress.max(),
        min_buffer=d.margin.min(),
        max_gross=d.max_exposure.max(),
        worst_day=daily.min(),
        best_day=daily.max(),
        sharpe=ratio(np.mean(daily) * np.sqrt(365), np.std(daily, ddof=1)),
        active_days=(d.entries > 0).sum(),
        trades=len(r),
        longs=(r.side > 0).sum(),
        win=ratio((net > 0).sum(), len(net)),
        pf=ratio(net[net > 0].sum(), -net[net < 0].sum()),
        median_minutes=qu(hours * 60, 0.5),
        under15=int((hours < 0.25).sum()),
        over4h=int((hours > 4).sum()),
        max_minutes=qu(hours * 60, 1.0),
        exposure=sec / (n * DAY),
        first_day=r.minute.min() // 1440,
        last_day=r.minute.max() // 1440,
        top5=net.nlargest(5).sum(),
        worst5=net.nsmallest(5).sum(),
        outside_top5=net.sum() - net.nlargest(5).sum(),
        price=price,
        paid=pay,
        received=inc,
        funding_n=d.settlements.sum(),
        proxy_bound=d.proxy_error.sum(),
        turnover=turn,
        fee=fees,
        execution=impact,
        all_in_budget_bp=ratio(pre_cost * 1e4, turn),
        actual_edge_bp=ratio((cash - 1000) * 1e4, turn),
        gross_per_trade=ratio(price, len(net)),
        net_trade=ratio(cash - 1000, len(net)),
        **{
            v: int(d[v].sum())
            for v in (
                "signals",
                "overlap",
                "attempts",
                "stale",
                "too_small",
                "no_tape",
                "no_capacity",
                "partial",
                "trims",
                "exit_wait",
                "submin",
                "barrier_conflicts",
            )
        },
        **{
            "out_" + w: int((r.reason == i).sum())
            for i, w in enumerate(WHY)
            if i not in (0, 5)
        },
    )


def changes(a, b, low, high):
    def as_keys(c):
        return c[:, 0].astype("i8") * 2 + (c[:, 1] > 0)

    x, y = a.tickets, b.tickets
    i, j = as_keys(x), as_keys(y)
    match, m, n = np.intersect1d(i, j, assume_unique=True, return_indices=True)
    in_scope = (match >= low * 2880) & (match < high * 2880)
    z = ~np.isclose(x[m, 2:], y[n, 2:], rtol=1.0e-10, atol=1.0e-8).all(1)
    return dict(
        original=int(((i >= low * 2880) & (i < high * 2880)).sum()),
        rebuilt=int(((j >= low * 2880) & (j < high * 2880)).sum()),
        common=int(in_scope.sum()),
        changed_levels=int((in_scope & z).sum()),
    )


def response(m, events, y, rule, a, b):
    """Common timestamps across 0/2/10/120s, no cash assumption. Signal diagnostic only."""
    t = events.tickets
    delay = np.array([0, 2, 10, 120])
    fund = m.rates
    ft = fund.sec.to_numpy()
    paid = np.r_[0.0, (fund.rate * fund.px).cumsum().to_numpy()]
    for horizon in [15, 60, 240]:
        valid = (t[:, 0] >= a * 1440) & ((t[:, 0] + horizon + 2) < b * 1440)
        x = t[valid, 0].astype("i8")
        direction = t[valid, 1, None]
        start = x[:, None] * 60 + delay
        stop = start + horizon * 60
        buy = m.seconds[start, 0] * 1.0e-4
        sell = m.seconds[stop, 0] * 1.0e-4
        ref = y[x, 0, None]
        good = (buy > 0) & (sell > 0) & (ref > 0)
        panel = good.all(1)
        if not len(x):
            panel = np.zeros(0, dtype=bool)
        cashflow = (
            paid[ft.searchsorted(stop, side="right")]
            - paid[ft.searchsorted(start, side="right")]
        )
        with np.errstate(divide="ignore", invalid="ignore"):
            chg = direction * (sell - buy) * 1e4 / buy
            total = direction * (sell - buy - cashflow) * 1e4 / buy
            change = direction * (buy / ref - 1) * 1e4

        def avg(z):
            return float(np.mean(z)) if len(z) else np.nan

        for j, s in enumerate(delay):
            matched = total[panel, j]
            yield dict(
                minutes=horizon,
                lag=s,
                signals=len(x),
                own_pairs=int(good[:, j].sum()),
                all_pairs=int(panel.sum()),
                mean_gross=avg(chg[panel, j]),
                mean_funded=avg(matched),
                median_funded=qu(matched, 0.5),
                from_close=avg(change[panel, j]),
                versus_2=avg(matched - total[panel, 1]),
                before_cost_win=avg(matched > 0),
                own_mean=avg(total[good[:, j], j]),
            )


def key_fields(e, r, f, d, tag):
    a = r.copy()
    a["order"] = np.arange(len(r))
    a["rule"] = tag
    z = f[["trade", "second", "lots", "price", "why", "request"]].copy()
    z["rule"] = tag
    return a, z


def process(s, stop, *, testing=False):
    if not testing:
        assert stop in (D1, HOLD_STOP)
    start = time.monotonic()
    extra = stop > D1
    m = load(s, stop, collect_seconds=True, publish=not testing)
    y = grid(m)
    print("assembled", s, m.days, round(time.monotonic() - start, 1), flush=True)
    if not extra and not testing:
        prefix_check(m)
    normal = m.signals()
    rebuilt = m.signals(rebuilt=True)
    m.reconstructed = None
    gc.collect()
    print("signals", s, round(time.monotonic() - start, 1), flush=True)
    rows = []
    audit = []
    daily = []
    ledgers = []
    trades = []
    difference = []
    horizons = []
    for rule in RULES:
        hold = rule == "HOLD"
        for period, (a, b) in intervals(rule, m.days).items():
            env = dict(symbol=s, rule=rule, period=period)
            path = normal[rule]
            if rule in SOURCE_DATES:
                difference.append(dict(**env, **changes(path, rebuilt[rule], a, b)))
                horizons.extend({**env, **v} for v in response(m, path, y, rule, a, b))
            choices = {**CASES, "rebuilt": CASES["standard"]}
            for name, case in choices.items():
                if testing and name not in ["standard", "rebuilt", "wait120", "gross"]:
                    continue
                variant = rebuilt[rule] if name == "rebuilt" else path
                tag = dict(**env, scenario=name)
                d, r, f = replay(variant, m.seconds, y, case, a, b, hold=hold)
                check = verify(d, r, f, case, y, m.seconds)
                audit.append(dict(**tag, **check))
                rows.append(dict(**tag, **stat(d, r)))
                if name == "standard":
                    daily.append(
                        d[["nav", "stress", "entries", "open", "turnover"]]
                        .reset_index()
                        .assign(**env)
                    )
                    if period in ("december", "whole"):
                        tr, legs = key_fields(variant, r, f, d, rule)
                        trades.append(tr)
                        ledgers.append(legs)
                if name in ("standard", "rebuilt") and period in (
                    "whole",
                    "late",
                    "december",
                ):
                    # Reassembled local traces for later paired-quote checks.
                    if not testing:
                        folder = CACHE / "paths" / s / period / name
                        folder.mkdir(parents=True, exist_ok=True)
                        r.to_parquet(folder / f"{rule}.parquet", index=False)
                        f.to_parquet(folder / f"{rule}_orders.parquet", index=False)
        print(s, rule, len(rows), round(time.monotonic() - start, 1), flush=True)
    if testing:
        return
    prefix = ("dec_" if extra else "") + s[:3].lower() + "_"
    for label, table in [
        ("performance", pd.DataFrame(rows)),
        ("accounting", pd.DataFrame(audit)),
        ("sensitivity", pd.DataFrame(difference)),
        ("response", pd.DataFrame(horizons)),
        ("daily", pd.concat(daily, ignore_index=True)),
        ("tickets", pd.concat(trades, ignore_index=True)),
        ("fills", pd.concat(ledgers, ignore_index=True)),
    ]:
        for c in table.select_dtypes(include="float"):
            if (
                table[c].notna().all()
                and (table[c].mod(1) == 0).all()
                and table[c].abs().max() < 1.0e12
            ):
                table[c] = table[c].astype("i8")
        csv(table, T / (prefix + label + ".csv.gz"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("period", choices=("test", "history", "december"))
    p.add_argument("--symbol", choices=ANCHORS, required=True)
    args = p.parse_args()
    process(
        args.symbol,
        {"test": date(2021, 6, 1), "history": D1, "december": HOLD_STOP}[args.period],
        testing=args.period == "test",
    )
