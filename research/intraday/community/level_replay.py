"""Replay and pair the archived dual-thrust and pivot rules at two clock rates."""

from __future__ import annotations

import argparse
from datetime import date
import gc
import numpy as np
import pandas as pd

from execution import Case, DAY, grid
from levels import RULES, evaluate, intraday
from level_model import replay
from market import load, csv
from orb_markets import binance, FIRST
from promo_data import MAIN
from promo_model import curve
from public_data import ROOT, T, D0, D1, CACHE, sha
from recipes import W
from research import stat
from time_base import trim_minutes, assert_clock
from uncertainty import inference, weights, logret

HISTORY = (date(2024, 1, 1), date(2025, 1, 1))
WORK = CACHE / "levels"
SYMS = ("BTCUSDT", "ETHUSDT", "BTCUSDC", "ETHUSDC")
LABELS = ("performance", "accounting", "daily", "signals", "tickets")
SCENARIOS = {
    "second": Case(),
    "wait10": Case(delay=10),
    "wait120": Case(delay=120),
    "defer": Case(),
    "minute": Case(),
    "gross": Case(0, 0),
    "fee_only": Case(cost=0),
    "stress": Case(cost=7),
    "worst_print": Case(adverse=True),
}


def stamp():
    return " ".join(
        sha(ROOT / k)
        for k in (
            "account.cpp",
            "level_model.py",
            "level_replay.py",
            "levels.py",
            "promo_model.py",
            "time_base.py",
            "execution.py",
            "orb_markets.py",
            "market.py",
            "ledger.py",
        )
    )


def get(s, probe):
    if s.endswith("USDT"):
        stop = date(2021, 3, 1) if probe else D1
        m = load(s, stop, collect_seconds=True, rebuild=False)
        return D0, m.seconds, grid(m), m.bars[W - 5760 :]
    stop = date(2024, 7, 1) if probe else D1
    m, y, _ = binance(s[:3], "USDC", stop)
    j = (MAIN - FIRST).days * 1440
    return MAIN, m.seconds[j * 60 :], trim_minutes(y, j), m.bars[W + j - 5760 :]


def prefixes(sec, x, events):
    # The complete-day version must give the same intraday result on prefixes.
    from levels import reference

    refs = reference(x)
    for d in np.unique(np.linspace(0, len(refs) - 1, 32, dtype=int)):
        for mode in ("second", "minute"):
            for cut in (7647, 41150, 74171):
                start = int(d) * DAY
                r = intraday(sec[start : start + cut], refs[d], mode == "minute")
                for name in RULES:
                    z = events[name, mode].orders
                    expected = z[(z[:, 0] >= start) & (z[:, 0] <= start + cut)]
                    assert (name in r) == bool(len(expected))
                    if name in r:
                        t, s, p, _ = r[name]
                        np.testing.assert_array_equal(
                            expected[0, :3], [start + t, s, p]
                        )


def single(s, probe, *, market=None):
    if market is None:
        base, seconds, y, raw = get(s, probe)
    else:
        assert not probe and s.endswith("USDT") and market.symbol == s
        assert market.days == (D1 - D0).days
        base, seconds, y, raw = (
            D0,
            market.seconds,
            grid(market),
            market.bars[W - 5760 :],
        )
    n = len(seconds) // DAY
    assert len(y) == 1440 * n and assert_clock(y) == 3 * n
    cases = np.full(len(y), 5.0) if s.endswith("USDT") else curve(base, n)
    gross = np.zeros_like(cases)
    all_events, quality = evaluate(seconds, raw)
    prefixes(seconds, raw, all_events)
    obs = pd.DataFrame(quality)
    obs["date"] = pd.date_range(base, periods=n, freq="D").strftime("%Y-%m-%d")
    obs["symbol"] = s
    periods = {"whole": (0, n)}
    if not probe:
        cut = (HISTORY[1] - base).days
        periods.update(late=(cut, n))
        if base == D0:
            v = (HISTORY[0] - base).days
            periods.update(early=(0, v), validation=(v, cut))
    performance, checks, daily, orders = [], [], [], []
    for name in RULES:
        for period, (a, b) in periods.items():
            for case, cfg in SCENARIOS.items():
                env = dict(symbol=s, rule=name, period=period, scenario=case)
                selection = all_events[name, "minute" if case == "minute" else "second"]
                fees = gross if case == "gross" else cases
                d, r, f, check = replay(
                    selection, seconds, y, cfg, fees, a, b, defer=case == "defer"
                )
                row = stat(d, r)
                row.update(
                    start=str(base + a * date.resolution),
                    stop=str(base + b * date.resolution),
                )
                performance.append(dict(**env, **row))
                checks.append(dict(**env, **check))
                if period == "late" and case in (
                    "second",
                    "minute",
                    "defer",
                    "wait10",
                    "wait120",
                ):
                    daily.append(
                        d[["nav", "stress", "entries"]].assign(
                            **env, step=np.arange(b - a)
                        )
                    )
                if period == "whole" and case in (
                    "second",
                    "minute",
                    "defer",
                    "wait10",
                    "wait120",
                ):
                    orders.append(r.assign(**env, epoch=str(base)))
        print(s, name, len(checks), flush=True)
    if not probe:
        folder = WORK / s
        folder.mkdir(exist_ok=True, parents=True)
        for label, table in zip(
            LABELS,
            (
                pd.DataFrame(performance),
                pd.DataFrame(checks),
                pd.concat(daily, ignore_index=True),
                obs,
                pd.concat(orders, ignore_index=True),
            ),
            strict=True,
        ):
            table.to_parquet(folder / f"{label}.parquet", index=False)
        (folder / "signature").write_text(stamp())


def joint(d):
    x = d.pivot(index="step", columns=["scenario", "symbol", "rule"], values="nav")
    assert x.shape == (699, 60)
    z = logret(x.second.to_numpy())
    rows = []
    for base in ("cash", "minute", "defer", "wait10", "wait120"):
        a = z if base == "cash" else z - logret(x[base].to_numpy())
        for size in (30, 90):
            q = inference(a, 365, size, weights(len(a), size))
            q[["symbol", "rule"]] = x.second.columns.to_frame(index=False)
            rows.append(q.assign(benchmark=base))
    return pd.concat(rows, ignore_index=True)


def shifts(x):
    rows = []
    for s, b in x.groupby("symbol"):
        for period, tag in (("whole", b), ("late", b[b.date >= "2025-01-01"])):
            for name in RULES:
                a = tag[name + "_second"].to_numpy()
                m = tag[name + "_minute"].to_numpy()
                two = (a != 0) & (m != 0)
                # At the one-minute opening boundary the minute clock can use a
                # last print before second 59 when that exact second was empty.
                earlier = two & (np.abs(m) < np.abs(a))
                assert np.all(np.abs(m[earlier]) == 60)
                same = two & (np.sign(m) == np.sign(a))
                lag = np.abs(m[same]) - np.abs(a[same])
                rows.append(
                    dict(
                        symbol=s,
                        rule=name,
                        period=period,
                        days=len(tag),
                        eligible=tag.available.sum(),
                        second=int((a != 0).sum()),
                        minute=int((m != 0).sum()),
                        lost=int(((a != 0) & (m == 0)).sum()),
                        minute_only=int(((a == 0) & (m != 0)).sum()),
                        changed=int((two & ~same).sum()),
                        aligned=int(same.sum()),
                        earlier_minute=int(earlier.sum()),
                        delay_median=np.median(lag) if len(lag) else np.nan,
                        delayed_over60=int((lag > 60).sum()),
                    )
                )
    return pd.DataFrame(rows)


def combine():
    for label in LABELS:
        values = []
        for s in SYMS:
            folder = WORK / s
            assert (folder / "signature").read_text() == stamp()
            values.append(pd.read_parquet(folder / f"{label}.parquet"))
        t = pd.concat(values, ignore_index=True)
        if label == "daily":
            csv(joint(t), T / "level_uncertainty.csv")
        if label == "signals":
            csv(shifts(t), T / "level_detection.csv")
        if label == "performance":
            assert len(t) == 324
        csv(t, T / f"level_{label}.csv.gz")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tasks", nargs="+", choices=[*SYMS, "combine"])
    cli.add_argument("--probe", action="store_true")
    args = cli.parse_args()
    for task in args.tasks:
        if task == "combine":
            assert not args.probe
            combine()
        else:
            single(task, args.probe)
            gc.collect()
