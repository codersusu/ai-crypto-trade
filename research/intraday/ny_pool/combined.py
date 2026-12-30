"""Synchronized inference for the search and path-dependent tape deletions.

No optimization. All intervals use the same calendar starts for every column.
The family deliberately includes both order caps, both lags and both ways of
working the residual quantity even when the paths are nearly identical.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import numpy as np
import pandas as pd

from account import BASE, IDX, Book
from base import CAL, HOURS, OUT, PERIODS, SRC, YEARS, read, save
from choose import RULES
from increment import choices
from paired import CORE, EXPANDED
from same_side import LAGS, daily_path, inputs
from uncertainty import BLOCK, NBOOT, bands, draw

MODES = ("tape", "wide", "direction")
NAMES = ("B36", "U36", "U36_range")


def removals(m, ids, v):
    """Rank by realized log growth once. Cash, no backfilling, on deleted dates."""
    coin = m.symbols[ids]
    day = m.days[ids]
    month = CAL[day].strftime("%Y-%m").to_numpy()
    r = np.log1p(v[:, IDX["net"]] / v[:, IDX["before"]])
    order = np.argsort(-r, kind="stable")
    top = (
        pd.Series(r)
        .groupby(coin)
        .sum()
        .sort_values(ascending=False, kind="stable")
        .index
    )
    best = pd.Series(r).groupby(month).sum().idxmax()
    masks = {
        "best1": np.isin(ids, ids[order[:1]]),
        "best5": np.isin(ids, ids[order[:5]]),
        "best10": np.isin(ids, ids[order[:10]]),
        "best_month": month == best,
        "top_coin": coin == top[0],
        "top3_coins": np.isin(coin, top[:3]),
        "LUNA": coin == "LUNA@",
        "ETH": coin == "ETH",
        "archive": np.isin(ids, read("crosscheck").oid),
        "long": m.inputs[m.index[ids], 0] > 0,
        "short": m.inputs[m.index[ids], 0] < 0,
    }
    meta = dict(
        top="|".join(top[:3]), month=best, day=CAL[day[order[0]]].strftime("%Y-%m-%d")
    )
    for name, drop in masks.items():
        yield "drop", name, "all", ids[~drop], {**meta, "omitted": int(drop.sum())}
    for year, span in YEARS.items():
        for key, bounds in [("year", span), ("from", (span[0], len(CAL)))]:
            yield key, year, bounds, m.select(ids, bounds), {}


def tape(mode):
    b = Book()
    p = b.picks[["B36", "U36"]].copy()
    p["U36_range"] = choices(b, read("risk_day", SRC))["U36_range"]
    path = SRC / ("direction_market.npz" if mode == "direction" else "tape_market.npz")
    m = Book(override=(b.x, b.feat, p, path))
    cash = (
        read(mode + "_accounts")
        .query("case=='base'")
        .set_index(["rule", "hours", "lag", "period"])
    )
    scenario = replace(BASE, share=0.001 if mode == "tape" else 0.01)
    raw = inputs("expanded")
    replay = []
    results = {}
    for rule in NAMES:
        for h in HOURS:
            for lag in LAGS:
                for period in PERIODS:
                    ids = m.select(rule, period)
                    v, _ = daily_path(m, ids, h, scenario, raw, lag)
                    target = cash.loc[(rule, h, lag, period)]
                    assert len(ids) == len(v)
                    assert abs(v[-1, IDX["after"]] - target.ending) < 1e-7
                    results[period, mode, rule, h, lag] = m.daily(ids, v, period)
                    if period != "all":
                        continue
                    for op, test, span, new, meta in removals(m, ids, v):
                        y = (
                            v
                            if np.array_equal(new, ids)
                            else daily_path(m, new, h, scenario, raw, lag)[0]
                        )
                        summary = m.summary(new[: len(y)], y, span)
                        replay.append(
                            dict(
                                mode=mode,
                                rule=rule,
                                hours=h,
                                lag=lag,
                                op=op,
                                test=test,
                                **meta,
                                **summary,
                            )
                        )
        print("replayed", mode, rule, len(replay), flush=True)
    return results, pd.DataFrame(replay)


def summarize(period, labels, data):
    raw = np.array(data).T
    reports = []
    for width in BLOCK:
        stats = bands(raw, draw(raw, width))
        rows = pd.DataFrame(labels, columns=["mode", "rule", "hours", "lag", "kind"])
        rows["period"] = period
        rows["block"] = width
        rows["draws"] = NBOOT
        for key, vals in stats.items():
            rows[key] = vals
            if key in ["mean", "lo", "hi", "sim_lo", "sim_hi"]:
                rows["annual_" + key] = np.expm1(vals * 365)
        reports.append(rows)
    print("family", period, raw.shape, flush=True)
    return reports


def append_matched(labels, data, period, values):
    with np.load(OUT / "paired_daily.npz") as f:
        for mode in MODES:
            for h in HOURS:
                ref = f[f"{period}_{mode}_B2_{h}"]
                for rule in (*CORE, *EXPANDED):
                    x = f[f"{period}_{mode}_{rule}_{h}"]
                    if rule in CORE:
                        labels.append((mode, rule, h, 500, "standalone"))
                        data.append(x)
                    else:
                        np.testing.assert_array_equal(x, values[mode, rule, h, 500])
                    if rule != "B2":
                        labels.append((mode, rule, h, 500, "matched"))
                        data.append(x - ref)
    assert len(labels) == 369 and len(set(labels)) == 369


def check_family(jobs):
    if jobs > 1:
        with ProcessPoolExecutor(max_workers=min(jobs, 3)) as pool:
            tapes = list(pool.map(tape, MODES))
    else:
        tapes = [tape(mode) for mode in MODES]
    save(
        pd.concat([y for _, y in tapes], ignore_index=True),
        OUT / "tape_sensitivity.csv.gz",
    )
    b = Book()
    more = choices(b, read("risk_day", SRC))
    picks = {**{r: b.picks[r].to_numpy() for r in RULES}, **more}
    accounts = pd.concat([read("performance"), read("add")])
    accounts = accounts.loc[accounts.case.eq("base")].set_index(
        ["rule", "hours", "period"]
    )
    reports = []
    extended = []
    for period in PERIODS:
        values = {}
        for rule, scheduled in picks.items():
            ids = b.select(scheduled[scheduled >= 0], period)
            for h in HOURS:
                path = b.path(ids, h)
                values["minute", rule, h, 0] = b.daily(ids, path, period)
                assert (
                    abs(
                        path[-1, IDX["after"]]
                        - accounts.loc[(rule, h, period), "ending"]
                    )
                    < 1e-7
                )
        for result, _ in tapes:
            for (window, *key), x in result.items():
                if window == period:
                    values[tuple(key)] = x
        labels = []
        data = []
        for (mode, rule, h, lag), x in values.items():
            ref = values["minute", "B2", h, 0]
            labels.append((mode, rule, h, lag, "standalone"))
            data.append(x)
            if rule != "B2":
                labels.append((mode, rule, h, lag, "relative"))
                data.append(x - ref)
        assert len(values) == 132 and len(labels) == 261
        reports.extend(summarize(period, labels, data))
        append_matched(labels, data, period, values)
        extended.extend(summarize(period, labels, data))
    answer = pd.concat(reports, ignore_index=True)
    assert (answer.n_tests <= 261).all() and (
        answer.annual_lo <= answer.annual_hi
    ).all()
    save(answer, OUT / "combined.csv.gz")
    family = pd.concat(extended, ignore_index=True)
    assert (family.n_tests == 369).all()
    save(family, OUT / "family.csv.gz")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", type=int, choices=[1, 2, 3], default=1)
    check_family(p.parse_args().jobs)
