"""Lockstep replay for supplemental strategies, separate from research.py."""

from __future__ import annotations

import argparse
from datetime import date
import time
import numpy as np
import pandas as pd

from channels import DATES, SLOW, all_extra
from execution import grid, CASES, replay
from ledger import verify
from market import load, csv
from public_data import D0, D1, ANCHORS, T, HOLD_STOP
from quotes import CACHE
from recipes import W
from research import intervals, N, key_fields, changes, stat
from bars import collapse, ema3
from recipes import emit


def periods(rule, n):
    first = (date.fromisoformat((DATES | SLOW)[rule]) - D0).days + 1
    if n > N:
        return {"december": (N, n)}
    z = intervals("CLOCK", n)
    if first < n:
        z["published"] = (max(0, first), n)
    return z


def prefix(x, all_scripts):
    # The uncapped EMA3 signal and clock must equal the original.
    bars = collapse(x, 180)
    buy, sell = ema3(bars)
    ref = emit(bars, 180, buy, close_l=sell)
    ema = all_scripts["EMA3_LONG"]
    np.testing.assert_array_equal(ema.tickets[:, :6], ref.tickets[:, :6])
    np.testing.assert_array_equal(ema.long_close, ref.long_close)
    days = (len(x) - W) // 1440
    assert (len(x) - W) % 1440 == 0
    for k in sorted(
        set([min(days - 1, 31), min(days - 1, 477), min(days - 1, 1736), days - 3])
    ):
        b = all_extra(x[: W + k * 1440])
        for r, v in b.items():
            first = all_scripts[r].prefix(k * 1440)
            np.testing.assert_allclose(
                v.tickets, first.tickets, rtol=1.0e-11, atol=1.0e-8, err_msg=r
            )
            np.testing.assert_array_equal(v.long_close, first.long_close)
            np.testing.assert_array_equal(v.short_close, first.short_close)
        print("checked new scripts through", k, flush=True)


def regimes(book, market):
    # A descriptive chart check. No position sizing, no inferences about
    # fully margined always-in-market accounts or capital compounding.
    v = book.tickets
    window = (date(2025, 12, 1) - D0).days
    public = (date(2025, 11, 24) - D0).days
    f = market.rates
    settle = f.sec.to_numpy()
    debit = np.r_[0.0, (f.rate * f.px).cumsum().to_numpy()]
    for p, a, b in [
        ("post_chart", 0, window),
        ("after_post", public, N),
        ("all", 0, N),
    ]:
        use = v[(v[:, 0] >= a * 1440) & (v[:, 0] < b * 1440)]
        t = use[:, 0].astype(int) * 60 + 2
        side = use[:-1, 1]
        entry, exit_ = t[:-1], t[1:]
        fund = (
            debit[settle.searchsorted(exit_, "right")]
            - debit[settle.searchsorted(entry, "right")]
        )
        o = market.seconds[entry, 0] * 1.0e-4
        c = market.seconds[exit_, 0] * 1.0e-4
        valid = (o > 0) & (c > 0)
        minutes = (exit_ - entry) / 60
        with np.errstate(divide="ignore", invalid="ignore"):
            gross = side * (c / o - 1.0) * 10000
            net = side * (c - o - fund) * 10000 / o - 6.0 * (1 + c / o)
        for i, s in enumerate(side):
            yield dict(
                period=p,
                entry=entry[i],
                exit=exit_[i],
                side=s,
                minutes=minutes[i],
                observed=valid[i],
                gross_bp=gross[i] if valid[i] else np.nan,
                funded_net_proxy=net[i] if valid[i] else np.nan,
            )


def process(s, stop, testing=False):
    begin = time.monotonic()
    extra = stop > D1
    m = load(s, stop, collect_seconds=True, rebuild=False)
    y = grid(m)
    book = all_extra(m.bars)
    if not extra:
        prefix(m.bars, book)
    rows = []
    checks = []
    accounts = []
    trades = []
    fills = []
    shifts = []
    for rule in DATES | SLOW:
        for period, (a, b) in periods(rule, m.days).items():
            env = dict(symbol=s, rule=rule, period=period)
            path = book[rule]
            if rule == "JOEL":
                shifts.append({**env, **changes(path, book["JOEL_LIVE"], a, b)})
            for name, case in CASES.items():
                if testing and name not in ("standard", "wait120"):
                    continue
                tag = dict(**env, scenario=name)
                d, r, f = replay(path, m.seconds, y, case, a, b, channels=True)
                checks.append(dict(**tag, **verify(d, r, f, case, y, m.seconds)))
                rows.append(dict(**tag, **stat(d, r)))
                if name == "standard":
                    accounts.append(
                        d[["nav", "stress", "entries", "open", "turnover"]]
                        .reset_index()
                        .assign(**env)
                    )
                    if period in ("december", "whole"):
                        tr, legs = key_fields(path, r, f, d, rule)
                        trades.append(tr)
                        fills.append(legs)
                    if period in ("whole", "late") and not testing:
                        folder = CACHE / "paths" / s / period / name
                        folder.mkdir(parents=True, exist_ok=True)
                        r.to_parquet(folder / f"{rule}.parquet", index=False)
                        f.to_parquet(folder / f"{rule}_orders.parquet", index=False)
        print(s, rule, len(rows), round(time.monotonic() - begin, 1), flush=True)
    if testing:
        return
    pre = ("dec_" if extra else "") + s[:3].lower() + "_extra_"
    for label, frame in (
        ("performance", pd.DataFrame(rows)),
        ("accounting", pd.DataFrame(checks)),
        ("daily", pd.concat(accounts, ignore_index=True)),
        ("tickets", pd.concat(trades, ignore_index=True)),
        ("fills", pd.concat(fills, ignore_index=True)),
        ("lag", pd.DataFrame(shifts)),
    ):
        csv(frame, T / (pre + label + ".csv.gz"))
    if not extra:
        csv(pd.DataFrame(regimes(book["EMA20_4H"], m)), T / (pre + "ema20.csv"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("period", choices=("test", "history", "december"))
    p.add_argument("--symbol", required=True, choices=ANCHORS)
    a = p.parse_args()
    process(
        a.symbol,
        dict(test=date(2021, 6, 1), history=D1, december=HOLD_STOP)[a.period],
        a.period == "test",
    )
