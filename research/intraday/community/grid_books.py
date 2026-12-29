"""Check post-only eligibility of simulated passive fills against archived quotes."""

from __future__ import annotations

import numpy as np
import pandas as pd

from grid_replay import BASE, RULES, stamp
from market import csv
from quotes import D0, epoch_ms, arrays, targets, stem
from public_data import T
from depth_history import days
from comparison import archived, decode
from venue_data import VENUES, COINS, JAN

DAY = 86400


def orders(c, v, p):
    folder = BASE / (c + "_" + v)
    assert (folder / "stamp").read_text() == stamp()
    frames = []
    origin = D0 if v == "USDT" else JAN
    for r in RULES:
        f = pd.read_parquet(folder / f"{p}_{r}.parquet")
        f = f[f.why.le(1)].drop_duplicates(["order", "submit", "entry", "why"]).copy()
        f["rule"] = r
        f["leg"] = np.where(f.why.eq(0), "open", "close")
        f["arrival"] = f.submit.astype("i8") + epoch_ms(origin) // 1000
        f["filled"] = f.second.astype("i8") + epoch_ms(origin) // 1000
        f["side"] = np.sign(f.units)
        frames.append(f)
    return pd.concat(frames, ignore_index=True)


def classify(a, bid, ask, valid):
    side = a.side.to_numpy()
    level = a.raw.to_numpy()
    take = np.where(side > 0, ask, bid)
    same = np.where(side > 0, bid, ask)
    cross = valid & (side * (level - take) >= -1e-8)
    improve = valid & ~cross & (side * (level - same) > 1e-8)
    at = valid & ~cross & (np.abs(level - same) <= 1e-8)
    behind = valid & ~cross & ~improve & ~at
    assert (cross | improve | at | behind).sum() == valid.sum()
    z = a[["arrival", "leg", "rule"]].copy()
    z["observed"] = valid
    z["cross"] = cross
    z["improves"] = improve
    z["at_best"] = at
    z["behind"] = behind
    z["wait_s"] = a.filled - a.arrival
    return z


def at(s, second):
    idx = second % 60
    return s[second // 60, np.where(idx == 0, 0, idx + 2)]


def check_bbo(c):
    f = orders(c, "USDT", "whole")
    out = []
    sym = c + "USDT"
    groups = {int(d): g for d, g in f.groupby(f.arrival // DAY)}
    for provider in ("um", "td"):
        for day, symbol, _ in targets(provider):
            if symbol != sym:
                continue
            start = epoch_ms(day) // 1000
            x = groups.get(start // DAY)
            if x is None:
                continue
            a = arrays(stem(provider, day, sym).with_suffix(".zst"))[0]
            t = x.arrival.to_numpy("i8")
            b = at(a, t - start)
            age = t - b[:, 0] / 1e6
            assert np.min(age) >= 0
            z = classify(x, b[:, 2], b[:, 4], (b[:, 0] > 0) & (age <= 1))
            end = x.filled.to_numpy("i8") + 60
            book = at(a, np.minimum(end - start, DAY - 1))
            valid = (
                (end < start + DAY) & (end - book[:, 0] / 1e6 <= 1) & (book[:, 0] > 0)
            )
            future = (book[:, 2] + book[:, 4]) * 0.5
            z["markout"] = np.where(valid, x.side * (future / x.raw - 1) * 1e4, np.nan)
            z["day"] = day
            z["source"] = provider
            z["asset"] = c
            z["venue"] = "USDT"
            out.append(z)
    return pd.concat(out, ignore_index=True)


def check_depth(c, v, frame, grid):
    symbol = c + ("F0:USTF0" if v == "Bitfinex" else v)
    book = decode(frame, grid, symbol, "local", 250.0)
    a = orders(c, v, "year")
    times = grid // 1000
    z = a[a.arrival.isin(times)].copy()
    i = np.searchsorted(times, z.arrival)
    b = book["a"][i]
    y = classify(
        z, b[:, 0, 0, 0], b[:, 1, 0, 0], book["valid"][i] & (book["age"][i] <= 5_000)
    )
    y["day"] = pd.to_datetime(y.arrival, unit="s", utc=True).dt.date
    y["source"] = "depth5"
    y["asset"] = c
    y["venue"] = v
    y["markout"] = np.nan
    return y


def summarise(df, details):
    cols = ["asset", "venue", "source", "rule", "leg"] + (["day"] if details else [])
    g = df.groupby(cols)
    y = g.agg(
        orders=("arrival", "size"),
        days=("day", "nunique"),
        observed=("observed", "sum"),
        crossed=("cross", "sum"),
        inside=("improves", "sum"),
        at_best=("at_best", "sum"),
        behind=("behind", "sum"),
        median_wait_s=("wait_s", "median"),
        matched_60=("markout", "count"),
        mean_60_bp=("markout", "mean"),
        median_60_bp=("markout", "median"),
    )
    return y.reset_index()


def run():
    frame, grid, _ = archived("local", days())
    result = []
    for c in COINS:
        result.append(check_bbo(c))
        for v in VENUES:
            result.append(check_depth(c, v, frame, grid))
    df = pd.concat(result, ignore_index=True)
    csv(summarise(df, False), T / "grid_quotes.csv")
    csv(summarise(df, True), T / "grid_quote_days.csv.gz")


if __name__ == "__main__":
    run()
