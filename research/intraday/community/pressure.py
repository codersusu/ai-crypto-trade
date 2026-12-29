"""How much of a known liquidation result survives a different market?

Identical exogenous minutes for all venues. The price and taker-flow peers
use public Binance USDT candles, not information about liquidated accounts.
"""

from __future__ import annotations

import argparse
from datetime import date
import gc
import hashlib

import numpy as np
import pandas as pd

from cascade_data import D0, D1, START, END, TEST, PERIODS
from cascade_events import book, episodic
from cascade_replay import CASES
from execution import Case
from market import csv
from orb_markets import binance, FIRST
from promo_model import curve, dated
from public_data import T, CACHE
from recipes import W
from research import stat
from time_base import assert_clock
from uncertainty import logret, weights, inference
import venue_data

OFFSET = (FIRST - D0).days
OUT = CACHE / "pressure"
COINS = ("BTC", "ETH")
VENUES = ("USDT", "USDC", "Bitfinex")
TAGS = ["asset", "venue", "source", "rule", "period"]
FILES = ("performance", "accounting", "daily")


def visible(x, start, end, days=28):
    """Sign from buyer taker turnover, thresholds fixed at prior UTC midnight."""
    assert days <= start < end and len(x) >= end * 1440
    q = 2 * x[:, 8] - x[:, 5]
    q[(x[:, 4] <= 0.0) | ~np.isfinite(x[:, 4])] = np.nan
    cut = np.asarray(
        [
            np.nanquantile(np.abs(q[(d - days) * 1440 : d * 1440]), 0.999)
            for d in range(start, end)
        ]
    )
    assert np.isfinite(cut).all()
    z = q[start * 1440 : end * 1440]
    take = np.flatnonzero(np.abs(z) > np.repeat(cut, 1440))
    i, side = episodic(take, -z[take], 0.0, 60)
    # Negative taker flow is a reversal buy. book(..., False, ...) changes
    # reversal geometry to continuation. Skip a signal beyond the tape.
    ok = i < (end - start) * 1440
    return i[ok] + start * 1440, side[ok], cut


def inputs(c, market):
    root = "cascade_" + c.lower() + "_"
    q = pd.read_csv(T / (root + "events.csv.gz"))
    assert q.asset.eq(c).all() and set(q.source) == {"liquidation", "price"}
    a = q[["source", "minute", "reversal"]].copy()
    i, s, cut = visible(market.bars[W:], START - OFFSET, END - OFFSET)
    active = pd.DataFrame(dict(source="flow", minute=i + OFFSET * 1440, reversal=s))
    t = pd.concat([a, active], ignore_index=True).assign(asset=c)
    d = pd.DataFrame(dict(day=np.arange(START, END), asset=c, threshold=cut))
    return t, d


def adapt(frame, offset):
    raw = frame.minute.to_numpy(dtype="i8")
    sign = frame.reversal.to_numpy(dtype="i1")
    keep = raw >= offset * 1440
    assert (np.diff(raw) > 60).all() and (np.abs(sign) == 1).all()
    return raw[keep] - offset * 1440, sign[keep]


def load(c, v):
    if v == "Bitfinex":
        m = venue_data.load(c, v)
        return m, venue_data.venue_grid(m, v), TEST
    m, y, _ = binance(c, v, D1)
    return m, y, OFFSET


def movement(f, days):
    h = np.c_[f.second.to_numpy("i8") + days * 86400, f.lots.to_numpy("i8")].astype(
        "<i8"
    )
    return hashlib.sha256(h.tobytes()).hexdigest()


def config(cost, key):
    info = CASES[key]
    return Case(0.0, info.cost, info.delay), np.zeros_like(
        cost
    ) if key == "gross" else cost


def cohort(c, v, plan, baseline):
    m, y, offset = load(c, v)
    assert m.days == END - offset
    assert_clock(y)
    if v == "USDT":
        plan, th = inputs(c, m)
        plan.to_csv(OUT / (c + "_events.csv"), index=False)
        th.to_csv(OUT / (c + "_thresholds.csv"), index=False)
    assert plan is not None
    normal = (
        curve(FIRST, m.days) if v == "USDC" else np.full(len(y), venue_data.FEES[v])
    )
    results = []
    audit = []
    paths = []
    for src in ("liquidation", "price", "flow"):
        clock = adapt(plan[plan.source.eq(src)], offset)
        for rule in ("continue", "reverse"):
            path = book(clock, rule == "reverse", 60, len(y))
            for period, (a, b) in PERIODS.items():
                if a < offset:
                    continue
                left, right = a - offset, b - offset
                size = ((clock[0] >= left * 1440) & (clock[0] < right * 1440)).sum()
                for name in CASES:
                    tag = dict(
                        asset=c,
                        venue=v,
                        source=src,
                        rule=rule,
                        period=period,
                        scenario=name,
                    )
                    cfg, cost = config(normal, name)
                    try:
                        d, t, f, check = dated(
                            path, m.seconds, y, cfg, cost, left, right
                        )
                    except ValueError as exc:
                        if not (
                            v == "Bitfinex"
                            and exc.args
                            and isinstance(exc.args[0], tuple)
                            and exc.args[0][0] == -2
                        ):
                            raise
                        results.append(dict(**tag, status="unclosed"))
                        audit.append(dict(**tag, status="unclosed"))
                        continue
                    check["global_hash"] = movement(f, offset)
                    if src != "flow" and v == "USDT":
                        assert (
                            check["global_hash"]
                            == baseline.loc[
                                (src, rule, 60, period, name), "movement_hash"
                            ]
                        ), tag
                    record = stat(d, t)
                    record.update(
                        start=str(D0 + date.resolution * a),
                        stop=str(D0 + date.resolution * b),
                    )
                    months = {"whole": 16, "y25": 5, "y26": 11}[period]
                    results.append(
                        dict(
                            **tag,
                            status="closed",
                            events=size,
                            **record,
                            surplus_month=(record["final"] - 1000) / months,
                        )
                    )
                    audit.append(dict(**tag, status="closed", **check))
                    if name == "standard":
                        paths.append(
                            d[["nav", "stress", "entries", "turnover"]].assign(
                                day=np.arange(a, b), **tag
                            )
                        )
        print(c, v, src, len(clock[0]), len(results), flush=True)
    for k, data in zip(
        FILES,
        (pd.DataFrame(results), pd.DataFrame(audit), pd.concat(paths)),
        strict=True,
    ):
        data.to_parquet(OUT / f"{c}_{v}_{k}.parquet", index=False)
    return plan


def process(c):
    OUT.mkdir(exist_ok=True, parents=True)
    baseline = pd.read_csv(T / ("cascade_" + c.lower() + "_accounting.csv")).set_index(
        ["source", "rule", "hold", "period", "scenario"]
    )
    plan = None
    for v in VENUES:
        plan = cohort(c, v, plan, baseline)
        gc.collect()


def uncertainty(daily):
    d = daily[daily.period == "y26"]
    x = d.pivot(index="day", columns=TAGS[:-1], values="nav")
    assert len(x) == END - TEST and x.shape[1] <= 36
    h = logret(x.to_numpy())
    rows = []
    for n in (30, 90):
        row = inference(h, len(x), n, weights(len(x), n))
        rows.append(pd.concat([x.columns.to_frame(index=False), row], axis=1))
    return pd.concat(rows, ignore_index=True)


def combine():
    for k in FILES:
        frame = pd.concat(
            [
                pd.read_parquet(OUT / f"{c}_{v}_{k}.parquet")
                for c in COINS
                for v in VENUES
            ],
            ignore_index=True,
        )
        if k != "daily":
            assert len(frame) == 504 and not frame.duplicated(TAGS + ["scenario"]).any()
        csv(frame, T / f"pressure_{k}.csv.gz")
        if k == "daily":
            csv(uncertainty(frame), T / "pressure_uncertainty.csv")
    for k in ("events", "thresholds"):
        frame = pd.concat(
            [pd.read_csv(OUT / f"{c}_{k}.csv") for c in COINS], ignore_index=True
        )
        csv(frame, T / f"pressure_{k}.csv.gz")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("parts", choices=COINS + ("combine",), nargs="+")
    for name in cli.parse_args().parts:
        if name == "combine":
            combine()
        else:
            process(name)
