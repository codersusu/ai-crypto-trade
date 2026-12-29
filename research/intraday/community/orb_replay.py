"""Falsification, not a rescan for new winners. No changes to the first ORB code."""

from __future__ import annotations

import argparse
from datetime import date
import exchange_calendars as xc
import numpy as np
import pandas as pd

from orb_markets import VENUES, FIRST, WARM, D1, price_scale, load
from orb_data import COINS, JAN
from quotes import CACHE, ROOT, sha
from recipes import emit
from bars import collapse
from venue_data import schedule
from market import csv
from public_data import T
from execution import Case, replay
from research import stat
from ledger import verify

SHIFT = {"09:30": 0, "03:30": -6, "08:30": -1, "10:30": 1, "15:30": 6}
NY = "09:30"
CLOCK = "fixed10"
WEEKEND = "weekend"
OUT = CACHE / "orb"
FILES = (
    "performance",
    "accounting",
    "daily",
    "tickets",
    "signals",
    "fills",
    "rates",
    "quality",
)


def events(b, hours=0, weekends=False, unconditional=False):
    origin = pd.Timestamp(WARM, tz="UTC")
    if weekends:
        t = pd.date_range(WARM, D1, freq="D")
        starts = (
            (t[t.weekday >= 5] + pd.Timedelta(hours=9, minutes=30))
            .tz_localize("America/New_York")
            .tz_convert("UTC")
        )
    else:
        dates = xc.get_calendar("XNYS", start=str(WARM), end="2026-12-31").schedule
        starts = pd.DatetimeIndex(dates.open) + pd.Timedelta(hours=hours)
    j = ((starts - origin) // pd.Timedelta(minutes=15)).to_numpy()
    a = np.zeros(len(b), bool)
    stop = np.zeros(len(b))
    if unconditional:
        t = j + 1  # 09:45 bar's end is 10:00
        a[t[(t >= 0) & (t < len(b))]] = True
        return emit(b, 15, long=a)
    o, h, low, c = (b[z].to_numpy() for z in ("open", "high", "low", "close"))
    for d in range(1, 9):
        ok = j[(j >= 0) & (j + d < len(b))]
        k = ok + d
        a[k] = (o[k] <= h[ok]) & (c[k] > h[ok]) & (low[ok] > 0)
        stop[k] = low[ok]
    return emit(b, 15, long=a, sl=stop, rr=1.5)


def schedules(m, v):
    z = collapse(m.bars, 15)
    reference = schedule(z, WARM)
    np.testing.assert_array_equal(reference.tickets, events(z).tickets)
    out = {NY: reference}
    if v != "Bybit":
        for key, h in SHIFT.items():
            if h:
                out[key] = events(z, h)
        out[WEEKEND] = events(z, weekends=True)
        out[CLOCK] = events(z, unconditional=True)
    return out


def periods(stop=D1):
    y25 = date(2025, 1, 1)
    published = date(2025, 4, 23)
    table = dict(
        whole=(FIRST, stop),
        y2024=(FIRST, y25),
        y2025=(y25, JAN),
        y2026=(JAN, stop),
        before2026=(FIRST, JAN),
        published=(published, stop),
    )
    return {
        k: ((x - FIRST).days, (min(y, stop) - FIRST).days)
        for k, (x, y) in table.items()
        if x < stop
    }


def scenarios(v, p):
    fee = {"Bybit": 5.5, "USDT": 5.0, "USDC": 4.0 if p == "y2026" else 5.0}[v]
    cfg = dict(
        standard=Case(fee),
        gross=Case(0, 0),
        stress=Case(fee, 7),
        wait10=Case(fee, delay=10),
        wait120=Case(fee, delay=120),
        worst_print=Case(fee, adverse=True),
        no_size_limit=Case(fee, cap=False),
    )
    if v == "USDC":
        cfg["other_fee"] = Case(9 - fee)
    return cfg


def iso(day):
    return str(FIRST + date.resolution * int(day))


def tag_info(v, c, period, name, case):
    return dict(asset=c, venue=v, period=period, window=name, scenario=case)


def simulate(m, y, c, v, stop):
    groups = schedules(m, v)
    scale = price_scale(c, v)
    history = {k: [] for k in FILES[:-2]}
    for name, e in groups.items():
        history["signals"].append(
            pd.DataFrame(
                dict(
                    asset=c,
                    venue=v,
                    window=name,
                    minute=e.tickets[:, 0].astype(int),
                    stop=e.tickets[:, 2] / scale,
                )
            )
        )
        for p, (left, right) in periods(stop).items():
            for case, cfg in scenarios(v, p).items():
                if name != NY and case != "standard":
                    continue
                tag = tag_info(v, c, p, name, case)
                d, r, f = replay(e, m.seconds, y, cfg, left, right)
                if v == "Bybit":
                    assert (r.exit // 86400 == r.minute // 1440).all()
                rec = stat(d, r)
                rec.update(
                    start=iso(left), stop=iso(right), fee_bp=cfg.fee, cost_bp=cfg.cost
                )
                history["performance"].append({**tag, **rec})
                history["accounting"].append(
                    {**tag, **verify(d, r, f, cfg, y, m.seconds)}
                )
                if case != "standard":
                    continue
                history["daily"].append(
                    d[
                        [
                            "nav",
                            "stress",
                            "entries",
                            "gross",
                            "fee",
                            "cost",
                            "paid",
                            "received",
                        ]
                    ]
                    .reset_index()
                    .assign(**tag)
                )
                if p == "whole":
                    for k in ("entry_px", "exit_px", "stop", "target"):
                        r[k] /= scale
                    f[["price", "reference"]] /= scale
                    r["quantity"] = r.lots * 0.001 * scale
                    f["quantity"] = f.lots * 0.001 * scale
                    history["tickets"].append(r.assign(**tag))
                    history["fills"].append(f.assign(**tag))
    output = {
        k: (
            pd.DataFrame(a)
            if k in ("performance", "accounting")
            else pd.concat(a, ignore_index=True)
        )
        for k, a in history.items()
    }
    y = m.rates.copy()
    y[["hi", "lo", "px"]] /= scale
    output["rates"] = y.assign(asset=c, venue=v)
    return output


def stamp():
    return " ".join(
        sha(ROOT / f)
        for f in (
            "orb_markets.py",
            "orb_replay.py",
            "account.cpp",
            "execution.py",
            "venue_data.py",
            "recipes.py",
            "bybit_trades.py",
            "bybit_data.py",
            "byscan.cpp",
        )
    )


def single(c, v, stop):
    m, y, quality = load(c, v, stop)
    output = simulate(m, y, c, v, stop)
    n = len(output["performance"])
    if stop == D1:
        folder = OUT / (c + "_" + v)
        folder.mkdir(exist_ok=True, parents=True)
        output["quality"] = quality
        for k, r in output.items():
            r.to_parquet(folder / (k + ".parquet"), index=False)
        (folder / "stamp").write_text(stamp())
    print(v, c, stop, n, "reconciled", flush=True)


def combine():
    results = {}
    for k in FILES:
        parts = []
        for c in COINS:
            for v in VENUES:
                root = OUT / (c + "_" + v)
                assert (root / "stamp").read_text() == stamp()
                if k == "quality" and v == "Bybit":
                    continue
                parts.append(pd.read_parquet(root / (k + ".parquet")))
        results[k] = pd.concat(parts, ignore_index=True)
    perf = results["performance"]
    assert len(perf) == (2 * 6) * ((8 + 6) + (7 + 6) + 7)
    for k, df in results.items():
        csv(df, T / ("orb_" + k + ".csv.gz"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", choices=(*VENUES, "combine"))
    p.add_argument("--coins", nargs="+", choices=COINS, default=COINS)
    p.add_argument("--stop", type=date.fromisoformat, default=D1)
    a = p.parse_args()
    if a.run == "combine":
        combine()
    else:
        for c in a.coins:
            single(c, a.run, a.stop)
