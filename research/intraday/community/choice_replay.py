"""Causal monthly selection, embargoed training and immutable December pick."""

from __future__ import annotations

import argparse
from datetime import date, timedelta
import gc
import math
import numpy as np
import pandas as pd
import channels
import market
import execution
import ledger
import tape
import choice_account

from public_data import D0, D1, ANCHORS, HOLD_STOP, monthdays, T
from post_replay import window
from time_base import trim_minutes
from recipes import SOURCE_DATES
from execution import CASES, DAY, DAYS, TRADES, FILLS

BEGIN = date(2025, 1, 1)
ORIGIN = date(2024, 7, 1)
DATES = {**SOURCE_DATES, **channels.DATES}
SCENARIOS = "standard gross low_fee stress wait10 wait120".split()
assert len(DATES) == 29


def month(tag):
    return date.fromisoformat(tag + "-01")


def dates(tag):
    d = month(tag)
    return d - timedelta(days=181), d - timedelta(days=1)


def clip(book, start, stop):
    return window(book.prefix(stop), start)


def choose(scores):
    """Only allow columns from the training accounts. Dates are exclusive."""
    assert set(scores) == {
        "month",
        "symbol",
        "rule",
        "train_start",
        "train_stop",
        "published",
        "final",
        "trades",
    }
    assert not scores.duplicated(["month", "symbol", "rule"]).any()
    assert np.isfinite(scores.final).all()
    rows = []
    for tag, a in scores.groupby("month", sort=True):
        start, stop = dates(tag)
        assert a.train_start.eq(str(start)).all() and a.train_stop.eq(str(stop)).all()
        assert (
            a.published.eq(a.rule.map(DATES)).all() and a.published.lt(str(start)).all()
        )
        a = a.loc[a.trades.ge(10)].sort_values(
            ["final", "symbol", "rule"], ascending=[False, True, True]
        )
        best = a.iloc[0] if len(a) else None
        invest = best is not None and best.final > 1000
        rows.append(
            dict(
                month=tag,
                train_start=start,
                train_stop=stop,
                eligible=len(a),
                symbol=best.symbol if invest else "CASH",
                rule=best.rule if invest else "CASH",
                best_final=best.final if best is not None else np.nan,
                best_trades=int(best.trades) if best is not None else 0,
            )
        )
    return pd.DataFrame(rows)


def universe(sym, stop):
    m = market.load(sym, stop=stop, collect_seconds=False, rebuild=False)
    y = execution.grid(m)
    sig = m.signals()
    sig.update(channels.all_extra(m.bars))
    k = (ORIGIN - D0).days * 1440
    return trim_minutes(y, k), {key: window(sig[key], k) for key in DATES}


def assemble(sym, stop):
    sec = np.empty(((stop - ORIGIN).days * DAY, 5), dtype="i4")
    i = 0
    for tag in monthdays(ORIGIN, stop):
        x = tape.load(sym, tag)[: len(sec) - i]
        sec[i : i + len(x)] = x
        i += len(x)
    assert i == len(sec)
    return sec


def train(sym, info, months, stop):
    y, h = info
    sec = assemble(sym, stop)
    out = []
    for tag in months:
        start, end = dates(tag)
        a, b = ((d - ORIGIN).days * 1440 for d in [start, end])
        assert a >= 0 and b <= len(y) and b - a == 180 * 1440
        grid = trim_minutes(y[:b], a)
        blocks = sec[a * 60 : b * 60]
        for rule, published in DATES.items():
            if published >= str(start):
                continue
            signal = clip(h[rule], a, b)
            d, r, f = execution.replay(
                signal, blocks, grid, CASES["standard"], 0, 180, channels=True
            )
            ledger.verify(d, r, f, CASES["standard"], grid, blocks)
            out.append(
                dict(
                    month=tag,
                    symbol=sym,
                    rule=rule,
                    train_start=str(start),
                    train_stop=str(end),
                    published=published,
                    final=round(float(d.nav.iat[-1]), 8),
                    trades=len(r),
                )
            )
        print("train", tag, sym, len(out), flush=True)
    return out


def idle(n, cash):
    d = pd.DataFrame(0.0, columns=DAYS, index=pd.RangeIndex(n, name="day"))
    d[["nav", "low", "high", "margin"]] = cash
    return (
        d,
        pd.DataFrame(columns=TRADES, dtype=float),
        pd.DataFrame(columns=FILLS, dtype=float),
        dict(nav_error=0, entry_error=0, cash_error=0),
    )


def month_path(tag, end, info, sym):
    k = (month(tag) - ORIGIN).days * 1440
    count = (end - month(tag)).days * 1440
    y, h = info
    sec = tape.load(sym, tag)[: count * 60]
    return (
        sec,
        trim_minutes(y[: k + count], k),
        {rule: clip(book, k, k + count) for rule, book in h.items()},
    )


def forward_checks(a, info):
    # These are prospective comparisons after locking the plan. Each starts at 1,000.
    out = []
    for tag, group in a.groupby("month", sort=True):
        if tag >= D1.isoformat()[:7]:
            continue
        end = (month(tag) + timedelta(days=32)).replace(day=1)
        g = (
            group[group.trades.ge(10)]
            .sort_values(["final", "symbol", "rule"], ascending=[False, True, True])
            .copy()
        )
        n = math.ceil(len(g) / 5)
        g["rank"] = np.arange(1, len(g) + 1)
        g["bucket"] = np.select(
            [g["rank"] <= n, g["rank"] > len(g) - n],
            ["first", "last"],
            default="middle",
        )
        for sym, u in g.groupby("symbol", sort=True):
            sec, y, h = month_path(tag, end, info[sym], sym)
            for pick in u.itertuples():
                d, r, f = execution.replay(
                    h[pick.rule],
                    sec,
                    y,
                    CASES["standard"],
                    0,
                    (end - month(tag)).days,
                    channels=True,
                )
                ledger.verify(d, r, f, CASES["standard"], y, sec)
                out.append(
                    dict(
                        month=tag,
                        rank=pick.rank,
                        bucket=pick.bucket,
                        rule=pick.rule,
                        symbol=sym,
                        train_final=pick.final,
                        next_final=d.nav.iat[-1],
                        next_trades=len(r),
                    )
                )
    u = pd.DataFrame(out).sort_values(["month", "rank"])
    summary = []
    for tag, a in u.groupby("month"):
        row = dict(
            month=tag,
            eligible=len(a),
            positive=a.next_final.gt(1000).sum(),
            median=a.next_final.median(),
        )
        for bucket, g in a.groupby("bucket"):
            row[bucket + "_avg"] = g.next_final.mean()
            row[bucket + "_n"] = len(g)
        summary.append(row)
    return u, pd.DataFrame(summary)


def simulate(plan, info, stop, capital, period):
    wallet = {key: float(capital[key]) for key in SCENARIOS}
    peak = wallet.copy()
    daily = []
    monthly = []
    trades = []
    fills = []
    for pick in plan.itertuples():
        tag = pick.month
        start = month(tag)
        end = min((start + timedelta(days=32)).replace(day=1), stop)
        if start >= stop:
            continue
        n = (end - start).days
        if pick.symbol != "CASH":
            sec, y, h = month_path(tag, end, info[pick.symbol], pick.symbol)
        for key in SCENARIOS:
            tags = dict(
                period=period,
                month=tag,
                scenario=key,
                symbol=pick.symbol,
                rule=pick.rule,
            )
            before = wallet[key]
            if pick.symbol == "CASH":
                d, r, f, check = idle(n, before)
            else:
                d, r, f, check = choice_account.replay(
                    h[pick.rule], sec, y, CASES[key], before
                )
            wallet[key] = float(d.nav.iat[-1])
            d.stress = np.maximum(d.stress, 1 - d.low / peak[key])
            peak[key] = max(peak[key], float(d.high.max()))
            daily.append(
                d.assign(
                    date=pd.date_range(start, periods=n).strftime("%Y-%m-%d"), **tags
                )
            )
            if len(r):
                trades.append(
                    r.assign(ticket=np.arange(len(r)), net=r.after - r.before, **tags)
                )
                fills.append(f.assign(**tags))
            monthly.append(
                dict(
                    **tags,
                    days=n,
                    start_nav=before,
                    final=wallet[key],
                    net=wallet[key] - before,
                    trades=len(r),
                    fills=len(f),
                    stress=d.stress.max(),
                    **check,
                )
            )
        print("applied", period, tag, pick.symbol, pick.rule, flush=True)
    days = pd.concat(daily, ignore_index=True)
    months = pd.DataFrame(monthly)
    keys = ["period", "month", "scenario", "symbol", "rule"]
    tr = (
        pd.concat(trades, ignore_index=True)
        if trades
        else pd.DataFrame(columns=TRADES + ["ticket", "net"] + keys)
    )
    fl = (
        pd.concat(fills, ignore_index=True)
        if fills
        else pd.DataFrame(columns=FILLS + keys)
    )
    stats = []
    for key in SCENARIOS:
        d = days[days.scenario.eq(key)]
        a = months[months.scenario.eq(key)]
        r = tr[tr.scenario.eq(key)]
        win = wallet[key] - capital[key]
        np.testing.assert_allclose(
            win,
            d.gross.sum()
            - d.cost.sum()
            - d.fee.sum()
            - d.paid.sum()
            + d.received.sum(),
            atol=1e-6,
        )
        np.testing.assert_allclose(win, r.net.sum(), atol=1e-6)
        top = sorted((x for x in r.net if x > 0), reverse=True)[:5]
        stats.append(
            dict(
                period=period,
                scenario=key,
                days=len(d),
                months=len(a),
                active=a.symbol.ne("CASH").sum(),
                start_nav=capital[key],
                final=wallet[key],
                net=win,
                trades=len(r),
                stress=d.stress.max(),
                gross=d.gross.sum(),
                cost=d.cost.sum(),
                fee=d.fee.sum(),
                funding=d.received.sum() - d.paid.sum(),
                proxy_bound=d.proxy_error.sum(),
                positive_months=a.net.gt(0).sum(),
                best_month=a.net.max(),
                worst_month=a.net.min(),
                less_best5=win - sum(top),
                margin_min=d.margin.min(),
                max_exposure=d.max_exposure.max(),
            )
        )
    return dict(
        performance=pd.DataFrame(stats), months=months, daily=days, trades=tr, fills=fl
    ), wallet


def save(name, frame):
    plain = name in {"plan", "performance", "summary", "dec_performance"}
    path = T / ("choice_" + name + ".csv" + ("" if plain else ".gz"))
    frame.to_csv(
        path,
        index=False,
        float_format="%.17g",
        compression=None if plain else {"method": "gzip", "mtime": 0},
    )


def run(held):
    stop = HOLD_STOP if held else D1
    tag = D1.isoformat()[:7]
    emit = {}
    capital = {key: 1000.0 for key in SCENARIOS}
    if held:
        a = pd.read_csv(T / "choice_scores.csv.gz", float_precision="round_trip")
        plan = choose(a)
        pd.testing.assert_frame_equal(
            plan.astype({"train_start": "str", "train_stop": "str"}),
            pd.read_csv(T / "choice_plan.csv"),
        )
        p = plan[plan.month.eq(tag)]
        assert len(p) == 1
        for sym in p.symbol:
            if sym != "CASH":
                emit[sym] = universe(sym, stop)
        prior = (
            pd.read_csv(T / "choice_performance.csv", float_precision="round_trip")
            .set_index("scenario")
            .final.to_dict()
        )
        held_out, _ = simulate(p, emit, stop, capital, "fresh")
        carry, _ = simulate(p, emit, stop, prior, "continue")
        for k in held_out:
            save("dec_" + k, pd.concat([held_out[k], carry[k]], ignore_index=True))
    else:
        results = []
        tags = monthdays(BEGIN, D1) + [tag]
        for sym in ANCHORS:
            emit[sym] = universe(sym, stop)
            gc.collect()
            results.extend(train(sym, emit[sym], tags, stop))
            gc.collect()
        a = pd.DataFrame(results)
        plan = choose(a)
        assert len(plan) == 24
        save("scores", a)
        save("plan", plan)
        other, summary = forward_checks(a, emit)
        save("comparison", other)
        save("summary", summary)
        paths, _ = simulate(plan, emit, stop, capital, "late")
        for k, f in paths.items():
            save(k, f)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("period", choices=["history", "december"])
    run(cli.parse_args().period == "december")
