"""Matched gross and cost paths for the two bounded-inventory implementations."""

from __future__ import annotations

import argparse
from datetime import date
import time
import numpy as np
import pandas as pd

from grid_model import RULES, cases, simulate, reconcile
from quotes import CACHE, ROOT, sha, D0, D1
from public_data import T
from market import csv, load
from execution import grid, STEP
import venue_data as venue
from uncertainty import weights, inference, logret

BASE = CACHE / "grid"
FILES = ("performance", "accounting", "daily")
HEAD = ("asset", "venue", "rule", "period", "scenario")
VENUES = venue.VENUES


def windows(v, stop=D1):
    origin = D0 if v == "USDT" else venue.JAN
    y24, y25 = date(2024, 1, 1), date(2025, 1, 1)
    dates = {"year": (venue.JAN, D1)}
    if v == "USDT":
        dates = {
            "whole": (D0, D1),
            "validation": (y24, y25),
            "late": (y25, D1),
            **dates,
        }
    return {
        k: ((x - origin).days, (min(y, stop) - origin).days)
        for k, (x, y) in dates.items()
        if x < stop
    }


def measures(d, f):
    final = d.nav.iloc[-1]
    cash = np.r_[1000.0, d.nav]
    n = len(d)
    entry = f.why == 0
    units = f.units.cumsum()
    complete = f[units == 0]
    net = np.diff(np.r_[1000.0, complete.cash])
    hours = (complete.second - complete.entry).to_numpy() / 3600.0
    paired = complete.why.eq(1).to_numpy()
    forced = complete.why.eq(2).to_numpy()
    closed = d.inventory.iloc[-1] == 0
    assert len(complete) == d.flat.sum()
    assert entry.sum() == d.entries.sum()
    assert int(paired.sum()) == d.paired.sum() and int(forced.sum()) == d.forced.sum()
    assert len(f) == d.current_fills.sum()
    if closed:
        assert abs(1000 + net.sum() - final) < 1e-6
    fields = [
        "gross",
        "fees",
        "impact",
        "funding",
        "turn",
        "volume_passive",
        "settlements",
        "price_error",
        "entries",
        "flat",
        "forced",
        "cross",
        "partial",
        "submin",
        "pending",
        "eligible",
        "reject",
        "stale",
        "too_small",
        "strict_miss",
        "capacity_skip",
        "ambiguous",
        "cancel_risk",
        "passive_pnl",
        "force_pnl",
        "cross_pnl",
        "current_fills",
        "maker",
        "opened_long",
        "paired",
    ]
    s = d[fields].sum().to_dict()
    count = len(complete)
    return dict(
        status="closed" if closed else "open",
        days=n,
        final=final,
        total=final / 1000.0 - 1,
        cagr=np.expm1(np.log(final / 1000.0) * 365 / n)
        if n >= 365 and closed
        else np.nan,
        drawdown=np.max(1 - cash / np.maximum.accumulate(cash)),
        stress=d.stress.max(),
        max_exposure=d.max_exposure.max(),
        min_buffer=d.margin_min.min(),
        carry=d.carry.iloc[-1],
        position=d.inventory.iloc[-1] * STEP,
        worst_day=np.min(cash[1:] / cash[:-1] - 1),
        exposure=d.exposure_seconds.sum() / (n * 86400.0),
        median_minutes=np.median(hours) * 60 if count else np.nan,
        max_minutes=hours.max() * 60 if count else np.nan,
        over4h=(hours > 4).sum(),
        under15=(hours < 0.25).sum(),
        win=(net > 0).mean() if count else np.nan,
        paired_net=net[paired].sum(),
        forced_net=net[forced].sum(),
        cross_net=net[~paired & ~forced].sum(),
        worst=net.min() if count else np.nan,
        top5=np.sort(net)[-5:].sum(),
        paired_win=int((net[paired] > 0).sum()),
        outside_top5=np.sort(net)[:-5].sum(),
        edge_bp=(s["gross"] + s["funding"]) * 1e4 / s["turn"] if s["turn"] else np.nan,
        maker_ceiling_bp=(final - 1000 + f.fee[f.why <= 1].sum())
        * 1e4
        / s["volume_passive"]
        if s["volume_passive"] and closed
        else np.nan,
        **s,
    )


def replay(m, y, v, c, stop=D1, trial=False):
    a = BASE / (c + "_" + v)
    if not trial:
        a.mkdir(parents=True, exist_ok=True)
    tick = 0.0 if v == "Bitfinex" else {"BTC": 0.1, "ETH": 0.01}[c]
    data = {name: [] for name in FILES}
    for p, (left, right) in windows(v, stop).items():
        for rule in RULES:
            for name, cfg in cases(v).items():
                t0 = time.monotonic()
                d, f = simulate(m.seconds, y, cfg, rule, left, right, tick)
                info = dict(asset=c, venue=v, period=p, rule=rule, scenario=name)
                rec = reconcile(m.seconds, y, d, f, cfg, rule)
                perf = measures(d, f)
                data["performance"].append({**info, **perf})
                data["accounting"].append({**info, **rec})
                if name == "standard":
                    data["daily"].append(d.reset_index().assign(**info))
                    # Detailed audit for matching the originally simulated maker fills to historical quotes.
                    if p in ("whole", "year") and not trial:
                        f.to_parquet(a / (p + "_" + rule + ".parquet"), index=False)
                print(
                    c,
                    v,
                    p,
                    rule,
                    name,
                    rec["fills"],
                    perf["status"],
                    round(time.monotonic() - t0, 2),
                    flush=True,
                )
    if not trial:
        for k, r in data.items():
            df = pd.concat(r, ignore_index=True) if k == "daily" else pd.DataFrame(r)
            df.to_parquet(a / (k + ".parquet"), index=False)
        (a / "stamp").write_text(stamp())


def stamp():
    return " ".join(
        sha(ROOT / f)
        for f in (
            "grid_sim.cpp",
            "grid_model.py",
            "grid_replay.py",
            "market.py",
            "venue_data.py",
            "execution.py",
        )
    )


def single(c, v, stop):
    trial = stop < D1
    if v == "USDT":
        m = load(c + "USDT", stop=stop, collect_seconds=True, rebuild=False)
        y = grid(m)
    else:
        m = venue.load(c, v, False)
        if trial:
            m = m.cut((stop - venue.JAN).days)
        y = venue.venue_grid(m, v)
        if v == "USDC" and trial:
            offset = (venue.JAN - D0).days * 1440
            from execution import floors

            y[:, 2] = floors(c + "USDT", (D1 - D0).days)[offset : offset + len(y)]
    assert np.isfinite(y[:, 2:]).all()
    return replay(m, y, v, c, stop, trial)


def tests(daily):
    rows = []
    for p, frame in daily.groupby("period"):
        y = frame.pivot(
            index="day", columns=["asset", "venue", "rule"], values="nav"
        ).sort_index()
        ids = y.columns.to_frame(index=False).assign(period=p)
        ret = logret(y.to_numpy())
        for block in (30, 90):
            res = inference(ret, min(len(y), 365), block, weights(len(y), block))
            rows.append(pd.concat([ids, res], axis=1))
    return pd.concat(rows, ignore_index=True)


def combine():
    for key in FILES:
        files = []
        for c in venue.COINS:
            for v in VENUES:
                a = BASE / (c + "_" + v)
                assert (a / "stamp").read_text() == stamp()
                x = pd.read_parquet(a / (key + ".parquet"))
                if v != "USDT" and key == "daily":
                    x.day += (venue.JAN - D0).days
                files.append(x)
        df = pd.concat(files, ignore_index=True)
        if key != "daily":
            assert len(df) == 144 and not df.duplicated(list(HEAD)).any()
        else:
            assert not df.duplicated([*HEAD, "day"]).any()
            csv(tests(df), T / "grid_uncertainty.csv")
        csv(df, T / ("grid_" + key + ".csv.gz"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("venue", choices=(*VENUES, "combine"))
    p.add_argument("--coins", nargs="+", choices=venue.COINS, default=venue.COINS)
    p.add_argument("--stop", type=date.fromisoformat, default=D1)
    a = p.parse_args()
    if a.venue == "combine":
        combine()
    else:
        for c in a.coins:
            single(c, a.venue, a.stop)
