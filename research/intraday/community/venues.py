"""Fee-venue falsification: own signals, same USDT signals, own market records."""

from __future__ import annotations

import argparse
import gc
import time
from datetime import timedelta
import numpy as np
import pandas as pd

from execution import Case, DAY, replay
from ledger import verify
from research import RULES, stat, key_fields
from recipes import SOURCE_DATES
from quotes import CACHE, sha, ROOT
from market import csv
from public_data import T
from venue_data import (
    FEES,
    VENUES,
    COINS,
    JAN,
    N,
    HALF,
    generate,
    load,
    venue_grid,
    conversions,
)

PERIODS = {"year": (0, N), "h1": (0, HALF), "h2": (HALF, N)}
FOLDER = CACHE / "venues"
FILES = ("performance", "accounting", "daily", "tickets", "fills")


def cases(v):
    fee = FEES[v]
    base = Case(fee)
    experiments = dict(
        standard=base,
        fee_only=Case(fee, 0),
        gross=Case(0, 0),
        stress=Case(fee, 7),
        wait10=Case(fee, 1, 10),
        wait120=Case(fee, 1, 120),
        no_size_limit=Case(fee, cap=False),
        no_both_limits=Case(fee, cap=False),
        worst_print=Case(fee, adverse=True),
    )
    if v == "Bitfinex":
        experiments["next_rate"] = base
        experiments["fund_other_px"] = base
        experiments["zero_funding"] = base
    else:
        experiments["discount"] = Case(fee * 0.90)
    return experiments


def alternatives(m, v, normal):
    relaxed = normal.copy()
    # Relax lagged size only where there was an actual trade.
    relaxed[relaxed[:, 1] > 0, 1] = 1.0e12
    out = {"no_both_limits": relaxed}
    if v == "Bitfinex":
        f = m.rates
        i = f.sec.to_numpy(dtype="i8") // 60
        assert np.isfinite(f.after_rate).all() and (f.derivative > 0).all()
        for name, col, val in [
            ("next_rate", 4, f.after_rate),
            ("fund_other_px", 5, f.derivative),
            ("zero_funding", 4, np.zeros(len(i))),
        ]:
            grid = normal.copy()
            grid[i, col] = val
            out[name] = grid
    return out


def root(c, v):
    return FOLDER / (c + "_" + v)


def check_prefix(m, book):
    for until in (31, 181, 300):
        shorter = generate(m.cut(until))
        for rule, z in shorter.items():
            first = book[rule].prefix(until * 1440)
            np.testing.assert_allclose(
                z.tickets, first.tickets, atol=1.0e-8, rtol=1.0e-11, err_msg=rule
            )
            np.testing.assert_array_equal(z.long_close, first.long_close)
            np.testing.assert_array_equal(z.short_close, first.short_close)


def details(d, r):
    stats = stat(d, r)
    stats["start"] = str(JAN + timedelta(days=int(d.index[0])))
    stats["stop"] = str(JAN + timedelta(days=int(d.index[-1] + 1)))
    stats["notional_in"] = (r.entry_px * r.lots * 0.001).sum()
    stats["targeted"] = (r.entry_px * r.want * 0.001).sum()
    return stats


def stamp_file(folder):
    return folder / "code.txt"


def stamp():
    return " ".join(
        sha(ROOT / f)
        for f in (
            "venue_data.py",
            "venues.py",
            "account.cpp",
            "recipes.py",
            "execution.py",
            "ledger.py",
            "research.py",
        )
    )


def single(c, v):
    now = time.monotonic()
    m = load(c, v, publish=True)
    data = generate(m)
    check_prefix(m, data)
    w = venue_grid(m, v)
    alt = alternatives(m, v, w)
    dest = root(c, v)
    dest.mkdir(exist_ok=True, parents=True)
    rows = []
    audit = []
    daily = []
    ledgers = []
    trades = []
    for rule in RULES:
        path = data[rule]
        for period, (start, end) in PERIODS.items():
            info = dict(asset=c, venue=v, period=period, rule=rule)
            for name, case in cases(v).items():
                tag = dict(**info, scenario=name)
                y = alt.get(name, w)
                try:
                    d, r, f = replay(
                        path, m.seconds, y, case, start, end, hold=rule == "HOLD"
                    )
                except ValueError as exc:
                    if not (
                        exc.args
                        and isinstance(exc.args[0], tuple)
                        and exc.args[0][0] == -2
                    ):
                        raise
                    rows.append(dict(**tag, status="unclosed"))
                    audit.append(dict(**tag, status="unclosed"))
                    print("unclosed", tag, flush=True)
                    continue
                chk = verify(d, r, f, case, y, m.seconds)
                audit.append(dict(**tag, status="closed", **chk))
                rows.append(dict(**tag, status="closed", **details(d, r)))
                if name == "standard":
                    daily.append(
                        d[["nav", "stress", "entries", "open", "turnover"]]
                        .reset_index()
                        .assign(**info)
                    )
                    if period == "year":
                        tr, legs = key_fields(path, r, f, d, rule)
                        trades.append(tr.assign(asset=c, venue=v))
                        ledgers.append(legs.assign(asset=c, venue=v))
        print(c, v, rule, len(rows), round(time.monotonic() - now, 1), flush=True)
    tables = [pd.DataFrame(rows), pd.DataFrame(audit)] + [
        pd.concat(t, ignore_index=True) for t in (daily, trades, ledgers)
    ]
    for label, frame in zip(FILES, tables, strict=True):
        frame.to_parquet(dest / (label + ".parquet"), index=False)
    if v == "USDT":
        np.savez_compressed(
            dest / "common.npz", **{rule: data[rule].tickets for rule in SOURCE_DATES}
        )
    stamp_file(dest).write_text(stamp())


def combine():
    conversion = conversions()
    for label in FILES:
        dfs = []
        for c in COINS:
            for v in VENUES:
                path = root(c, v)
                assert stamp_file(path).read_text() == stamp()
                dfs.append(pd.read_parquet(path / (label + ".parquet")))
        table = pd.concat(dfs, ignore_index=True)
        if label == "performance":
            assert len(table) == len(RULES) * len(PERIODS) * len(COINS) * sum(
                len(cases(v)) for v in VENUES
            )
            table["usdt_overlay"] = table.final * np.where(
                table.venue == "USDC", table.period.map(conversion), 1.0
            )
        csv(table, T / ("venue_" + label + ".csv.gz"))


def sums(price, cost, direction, funding):
    entry, exit_ = price
    with np.errstate(divide="ignore", invalid="ignore"):
        gross = direction * (exit_ - entry) / entry * 1e4
        after = direction * (exit_ - entry - funding) / entry * 1e4
        eff = (1 + exit_ / entry) * cost
    return gross, after, after - eff


def sample(m, g, v, start, stop, side):
    obs1 = m.seconds[start]
    obs2 = m.seconds[stop]
    entry = obs1[:, 0] / 1.0e4
    exit_ = obs2[:, 0] / 1.0e4
    fund = m.rates
    rates = fund.sec.to_numpy()
    paid = np.r_[0.0, (fund.rate * fund.px).cumsum().to_numpy()]
    net = (
        paid[rates.searchsorted(stop, side="right")]
        - paid[rates.searchsorted(start, side="right")]
    )
    tradable = (entry > 0) & (exit_ > 0)
    inputs = g[start // 60]
    ref = inputs[:, 0]
    qty = (
        np.floor(
            np.minimum(250.0, inputs[:, 1] * 0.001)
            / np.where(ref > 0, ref, 1.0)
            * 1000.0
        )
        * 0.001
    )
    available = tradable & (ref > 0) & (qty > 0) & (ref * qty >= inputs[:, 2] - 1e-8)
    enough = (
        available
        & (entry * qty <= obs1[:, 4] * 0.01 + 1.0e-8)
        & (exit_ * qty <= obs2[:, 4] * 0.01 + 1.0e-8)
    )
    return (
        tradable,
        available,
        enough,
        *sums((entry, exit_), FEES[v] + 1.0, side, net),
    )


def avg(x):
    return float(np.mean(x)) if len(x) else np.nan


def matched(c):
    targets = root(c, "USDT")
    assert stamp_file(targets).read_text() == stamp()
    with np.load(targets / "common.npz") as f:
        source = {r: f[r] for r in SOURCE_DATES}
    results = {}
    for v in VENUES:
        m = load(c, v)
        g = venue_grid(m, v)
        for rule, data in source.items():
            for length in (15, 60, 240):
                start = data[:, 0].astype("i8") * 60 + 2
                stop = start + length * 60
                ok = stop < N * DAY
                results[rule, length, v] = sample(
                    m, g, v, start[ok], stop[ok], data[ok, 1]
                )
        del m, g
        gc.collect()
    for rule, z in source.items():
        for length in (15, 60, 240):
            start = z[:, 0].astype("i8") * 60 + 2
            stop = start + length * 60
            idx = stop < N * DAY
            obs = [results[rule, length, v] for v in VENUES]
            for period, (a, b) in PERIODS.items():
                in_scope = (start[idx] >= a * DAY) & (stop[idx] < b * DAY)
                common = in_scope & np.logical_and.reduce([d[0] for d in obs])
                full = in_scope & np.logical_and.reduce([d[2] for d in obs])
                for v, (t, available, enough, gross, funded, model) in zip(
                    VENUES, obs, strict=True
                ):
                    yield dict(
                        asset=c,
                        rule=rule,
                        venue=v,
                        period=period,
                        minutes=length,
                        signals=int(in_scope.sum()),
                        observed=int((in_scope & t).sum()),
                        legal=int((in_scope & available).sum()),
                        full=int((in_scope & enough).sum()),
                        matched=int(common.sum()),
                        matched_size=int(full.sum()),
                        gross_bp=avg(gross[common]),
                        funded_bp=avg(funded[common]),
                        net_bp=avg(model[common]),
                        diff_bp=avg(model[common] - obs[0][5][common]),
                        matched_size_net_bp=avg(model[full]),
                        own_net_bp=avg(model[t & in_scope]),
                        own_size_net_bp=avg(model[enough & in_scope]),
                    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=["replay", "combine", "matched"])
    p.add_argument("--asset", choices=COINS, nargs="+", default=COINS)
    p.add_argument("--venue", choices=VENUES, nargs="+", default=VENUES)
    args = p.parse_args()
    if args.task == "replay":
        for v in args.venue:
            for c in args.asset:
                single(c, v)
                gc.collect()
    if args.task == "combine":
        combine()
    if args.task == "matched":
        csv(
            pd.DataFrame([r for c in COINS for r in matched(c)]),
            T / "venue_common.csv.gz",
        )
