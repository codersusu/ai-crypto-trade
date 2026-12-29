"""Reprice 29 previously fixed strategies on the extended USDC contracts.

History was inspected previously. This evaluates fee sensitivity, not a
prospective test or a model of promotion assignment.
"""

from __future__ import annotations

import argparse
from datetime import date
import gc
import numpy as np
import pandas as pd

from bars import collapse, parse
from channels import DATES, all_extra
from execution import Case, replay
from market import csv
from orb_data import COINS, BASE, FIRST, JAN
from orb_markets import binance
from orb_replay import events, OUT, NY
from public_data import ROOT, T, CACHE, cal, D1, monthdays, spec, unpack, sha
from promo_data import MAIN
from promo_model import dated, scenarios
from recipes import W, SOURCE_DATES, area, all_signals
from uncertainty import inference, weights, logret
from research import stat
from venue_data import schedule
from time_base import trim_minutes
import tape

WORK = CACHE / "promo"
SPLIT = (JAN - MAIN).days
FIELDS = ("performance", "accounting", "daily", "regimes", "oi")
CODE = (
    "promo_model.py",
    "time_base.py",
    "promo_replay.py",
    "promo_data.py",
    "account.cpp",
    "recipes.py",
    "channels.py",
    "orb_markets.py",
    "orb_replay.py",
    "execution.py",
    "venue_data.py",
)
HIST = tuple(SOURCE_DATES) + tuple(DATES)


def stamp():
    return " ".join(sha(ROOT / f) for f in CODE)


def inputs(c, stop):
    m, y, quality = binance(c, "USDC", stop)
    name = c + "USDC"
    months = monthdays(BASE, stop)
    moments, profiles = [], []
    for k in months:
        f = tape.stem(name, k).with_suffix(".npz")
        first = max(0, (MAIN - date.fromisoformat(k + "-01")).days)
        with np.load(f) as z:
            bars = z["minute"][first * 1440 :]
            hist = z["histogram"][first:]
        tmp = bars[:, [4, 5, 10]]
        tmp[bars[:, 13] > 0] = np.nan
        moments.append(tmp)
        for a, h in zip(bars.reshape(-1, 1440, 14), hist, strict=True):
            used = a[:, 4] > 0
            profiles.append(
                area(h, a[used, 2].min(), a[used, 1].max())
                if used.any() and not a[:, 13].any()
                else [np.nan, np.nan]
            )
    oi, logs = [], []
    for d in cal(MAIN, stop):
        tag = str(d)
        f = spec("oi", name, tag)[0]
        if f.exists():
            assert sha(f) == f.with_suffix(".CHECKSUM").read_text().split()[0]
        x, rec = parse(unpack(f) if f.exists() else b"", tag, name)
        oi.append(x)
        logs.append(dict(asset=c, tag=tag, **rec))
    # FIRST to MAIN exactly spans the 122-day indicator warmup.
    x = m.bars[W:]
    actual = (stop - MAIN).days
    assert len(x) == W + actual * 1440 and len(profiles) == actual
    z = all_signals(
        m.symbol, x, np.concatenate(oi), np.concatenate(moments), np.array(profiles)
    )
    z["NY_ORB"] = schedule(collapse(x, 15), FIRST)
    z.update(all_extra(x))
    history = {r: z[r] for r in HIST}
    assert len(history) == 29
    # Compare against the original opening-range clock, including DST and closures.
    full = events(collapse(m.bars, 15))
    keep = full.tickets[full.tickets[:, 0] >= W].copy()
    keep[:, 0] -= W
    np.testing.assert_array_equal(history["NY_ORB"].tickets, keep)
    assert len(quality) == len(months)
    return m, y, history, full, pd.DataFrame(logs)


def regime_table(f, curve, first):
    dates = np.flatnonzero(np.r_[True, np.diff(curve) != 0])
    minute = f.second.to_numpy("i8") // 60
    volume = f.price.to_numpy() * f.lots.abs().to_numpy() * 0.001
    out = []
    for a, b in zip(dates, np.r_[dates[1:], len(curve)]):
        idx = (minute >= a) & (minute < b)
        estimate = volume[idx].sum() * curve[a] / 1e4
        fees = f.fee.to_numpy()[idx].sum()
        assert abs(estimate - fees) < 1e-6
        out.append(
            dict(
                first=str(pd.Timestamp(first) + pd.Timedelta(minutes=int(a))),
                stop=str(pd.Timestamp(first) + pd.Timedelta(minutes=int(b))),
                fee_bp=curve[a],
                fills=int(idx.sum()),
                turnover=volume[idx].sum(),
                paid=fees,
                mechanical_saving=volume[idx].sum() * 0.0005 - fees,
            )
        )
    return out


def original_check(c, v, r, case):
    p = OUT / f"{c}_USDC"
    x = pd.read_parquet(p / "performance.parquet")
    q = x.loc[(x.period == "whole") & (x.window == NY) & (x.scenario == case)]
    assert len(q) == 1 and q.trades.iat[0] == len(r)
    for k in ("final", "fee", "turnover", "price", "stress", "drawdown"):
        assert abs(q[k].iat[0] - v[k]) < 1e-6, (k, q[k].iat[0], v[k])


def single(c, stop=D1):
    m, y, history, full, quality = inputs(c, stop)
    print(c, "market assembled", m.days, flush=True)
    records, checks, daily, regimes = [], [], [], []
    for label, origin, paths in [
        ("orb", FIRST, {"NY_ORB": full}),
        ("all", MAIN, history),
    ]:
        k = (origin - FIRST).days * 1440
        grid = trim_minutes(y, k)
        seconds = m.seconds[k * 60 :]
        n = (stop - origin).days
        cases = scenarios(origin, n)
        spans = (
            {"orb": (0, n)}
            if label == "orb"
            else {"history": (0, min(SPLIT, n)), "year": (SPLIT, n), "whole": (0, n)}
        )
        for rule, book in paths.items():
            for period, (a, b) in spans.items():
                if a >= b:
                    continue
                tag = dict(asset=c, rule=rule, period=period)
                for case, (model, fees) in cases.items():
                    d, r, f, ck = dated(book, seconds, grid, model, fees, a, b)
                    row = stat(d, r)
                    row.update(
                        start=str(origin + date.resolution * a),
                        stop=str(origin + date.resolution * b),
                    )
                    records.append(dict(**tag, scenario=case, **row))
                    checks.append(dict(**tag, scenario=case, **ck))
                    if case == "calendar":
                        daily.append(
                            d[["nav", "stress", "entries", "fee", "paid", "received"]]
                            .reset_index()
                            .assign(**tag)
                        )
                        if period in ("orb", "whole"):
                            regimes.extend(
                                dict(**tag, **rec)
                                for rec in regime_table(f, fees, origin)
                            )
                    if period == "orb" and case in ("flat5", "flat4"):
                        # Both new and old engines check the *same* constant path.
                        old = replay(book, seconds, grid, Case(float(fees[0])), a, b)
                        for frame, ref in zip((d, r, f), old, strict=True):
                            pd.testing.assert_frame_equal(frame, ref, check_exact=True)
                        if stop == D1:
                            original_check(
                                c,
                                row,
                                r,
                                "standard" if case == "flat5" else "other_fee",
                            )
            print(c, label, rule, len(records), flush=True)
    if stop == D1:
        assert len(records) == len(checks) == 880
        path = WORK / c
        path.mkdir(parents=True, exist_ok=True)
        for name, value in zip(
            FIELDS,
            (
                pd.DataFrame(records),
                pd.DataFrame(checks),
                pd.concat(daily, ignore_index=True),
                pd.DataFrame(regimes),
                quality,
            ),
            strict=True,
        ):
            value.to_parquet(path / (name + ".parquet"), index=False)
        (path / "signature").write_text(stamp())


def uncertainty(frame):
    rows = []
    for p, x in frame.groupby("period"):
        y = x.pivot(index="day", columns=["asset", "rule"], values="nav")
        assert y.shape[1] == (2 if p == "orb" else 58)
        n = len(y)
        for block in (30, 90):
            out = inference(logret(y.to_numpy()), min(n, 365), block, weights(n, block))
            out[["asset", "rule"]] = y.columns.to_frame(index=False)
            rows.append(out.assign(period=p))
    return pd.concat(rows, ignore_index=True)


def combine():
    for k in FIELDS:
        parts = []
        for c in COINS:
            f = WORK / c
            assert (f / "signature").read_text() == stamp()
            parts.append(pd.read_parquet(f / (k + ".parquet")))
        df = pd.concat(parts, ignore_index=True)
        if k == "daily":
            csv(uncertainty(df), T / "promo_uncertainty.csv")
        if k == "performance":
            keys = ["asset", "period", "rule"]
            pivot = df.pivot(index=keys, columns="scenario", values="total")
            major = df[df.scenario.eq("calendar")].set_index(keys)[
                [
                    "days",
                    "trades",
                    "turnover",
                    "fee",
                    "final",
                    "stress",
                    "outside_top5",
                    "all_in_budget_bp",
                ]
            ]
            assert major.index.is_unique and major.index.sort_values().equals(
                pivot.index.sort_values()
            )
            scenario_returns = pivot.rename(columns={"stress": "stress_total"})
            csv(
                major.join(scenario_returns, validate="one_to_one").reset_index(),
                T / "promo_snapshot.csv",
            )
        csv(df, T / ("promo_" + k + ".csv.gz"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("assets", nargs="+", choices=[*COINS, "combine"])
    cli.add_argument("--stop", type=date.fromisoformat, default=D1)
    args = cli.parse_args()
    for c in args.assets:
        if c == "combine":
            combine()
        else:
            single(c, args.stop)
        gc.collect()
