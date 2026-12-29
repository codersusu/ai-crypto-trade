"""Post-selection diagnostics. No new portfolio is optimized or traded here."""

from __future__ import annotations

import argparse
import numpy as np
import pandas as pd

from bars import collapse, single
from channels import SLOW, pivot
from market import csv
from orb_markets import BASE, FIRST, D1, bn_settlements, settlements
from public_data import T, D0, monthdays
from promo_model import curve
from recipes import emit
from uncertainty import logret, inference, weights, B
import bybit_data as by


def cash(data):
    return data.gross - data.cost - data.fee + data.received - data.paid


def attribution(z):
    z = z.copy()
    z["net"] = z.after - z.before
    np.testing.assert_allclose(z.net, cash(z), atol=1.2e-8, rtol=0)
    np.testing.assert_allclose(z.before, np.r_[1000.0, z.after.to_numpy()[:-1]])
    dates = pd.Timestamp(D0) + pd.to_timedelta(z.entry, unit="s")
    z["year"] = dates.dt.strftime("%Y")
    z["month"] = dates.dt.strftime("%Y-%m")
    z["all"] = "whole"
    z["direction"] = np.where(z.side == 1, "long", "short")
    z["minutes"] = (z.exit - z.entry) / 60
    out = []
    for span in ("all", "year", "month"):
        for label, h in z.groupby(span):
            for side, g in [("both", h), *h.groupby("direction")]:
                row = dict(
                    span=span,
                    entry_period=label,
                    side=side,
                    trades=len(g),
                    positive=int((g.net > 0).sum()),
                    median_min=g.minutes.median(),
                    ex5=g.net.sum() - g.net.nlargest(5).sum(),
                    ex_year=g.net.sum() - g.groupby("year").net.sum().max(),
                    ex_month=g.net.sum() - g.groupby("month").net.sum().max(),
                )
                for value in "gross cost fee paid received net turnover".split():
                    row[value] = g[value].sum()
                row["net_bp"] = row["net"] / row["turnover"] * 1.0e4
                out.append(row)
    return pd.DataFrame(out)


def accounts():
    parts, detail = [], []
    for c in ("btc", "eth"):
        for suffix in ("", "_extra"):
            key = c + suffix
            y = pd.read_csv(
                T / (key + "_daily.csv.gz"),
                usecols="rule period day nav entries".split(),
            )
            y = y[(y.period == "whole") & ~y.rule.isin(["HOLD", "CLOCK", *SLOW])]
            parts.append(y.assign(asset=c.upper()))
        d = pd.read_csv(T / (c + "_extra_tickets.csv.gz"))
        z = d[d.rule == "PIVOT_VW"]
        detail.append(attribution(z).assign(asset=c.upper()))
    data = pd.concat(parts)
    nav = data.pivot(index="day", columns=["asset", "rule"], values="nav")
    entries = data.groupby(["asset", "rule"]).entries.sum()
    assert nav.shape == ((D1 - D0).days, 58) and np.isfinite(nav.to_numpy()).all()
    np.testing.assert_array_equal(nav.index, np.arange(len(nav)))
    returns = logret(nav.to_numpy())
    meta = nav.columns.to_frame(index=False).assign(
        trades=entries.loc[nav.columns].values
    )
    table = []
    for block in (30, 90):
        bounds = inference(returns, 365, block, weights(len(nav), block))
        table.append(pd.concat([meta, bounds], axis=1))
    u = pd.concat(table, ignore_index=True)
    attribution_table = pd.concat(detail, ignore_index=True)
    csv(u, T / "uncertainty_whole.csv")
    csv(attribution_table, T / "pivot_attribution.csv.gz")
    print(
        u.loc[
            u.rule.eq("PIVOT_VW"),
            [
                "asset",
                "block",
                "estimate",
                "lower",
                "upper",
                "simultaneous_lower",
                "p_joint",
            ],
        ].to_string(index=False),
        flush=True,
    )


MINUTES = (D1 - FIRST).days * 1440
WEEK = 7 * 1440


def inputs(c, v):
    if v == "Bybit":
        k = by.bars(c, "m1")
        m = by.bars(c, "mark1")[1440:]
        f = by.bars(c, "fund")
        r = settlements(f[:, 0].astype("i8"), f[:, 1], np.full(len(f), np.nan), m)
        fees = np.full(MINUTES, 5.5)
    else:
        s = c + v
        tags = monthdays(BASE, D1)
        n = (FIRST - BASE).days * 1440
        k = np.concatenate([single("m1", s, t)[0] for t in tags])[n - 1440 :]
        m = np.concatenate([single("mark1", s, t)[0] for t in tags])[n:]
        r = bn_settlements(s, m, tags, D1)
        fees = np.full(MINUTES, 5.0) if v == "USDT" else curve(FIRST, MINUTES // 1440)
    assert k.shape == (MINUTES + 1440, 9)
    b = collapse(k, 15)
    up, down = pivot(b)
    sig = emit(b, 15, up, down, offset=1440).tickets[:, :2].astype("i8")
    assert np.all(np.diff(sig[:, 0]) > 0)
    px = np.where(k[1440:, 4] > 0, k[1440:, 0], np.nan)
    return sig, px, fees, r


def pnl(px, fees, rates, decision, sign, horizon):
    """Basis points per unadjusted entry dollar. Settle on (entry,exit]."""
    i = decision + 1
    j = i + horizon
    valid = (i >= 0) & (j < len(px))
    pos = np.flatnonzero(valid)
    i, j, s = i[valid], j[valid], sign[valid]
    p, q = px[i], px[j]
    a, b = p * (1 + 1e-4 * s), q * (1 - 1e-4 * s)
    k = rates.sec.to_numpy()
    left = np.searchsorted(k, i * 60, "right")
    right = np.searchsorted(k, j * 60, "right")
    assert (right - left <= 1).all()
    cum = np.r_[0.0, (rates.rate.to_numpy() * rates.px.to_numpy()).cumsum()]
    gross = 1e4 * s * (q - p) / p
    impact = (p + q) / p
    fee = (fees[i] * a + fees[j] * b) / p
    funding = 1e4 * s * (cum[left] - cum[right]) / p
    net = gross - impact - fee + funding
    out = np.full((len(decision), 5), np.nan)
    out[pos] = np.column_stack((gross, impact, fee, funding, net))
    return out


def evaluate(source, target, px, fees, rates, h):
    t, side = source.T
    codes = set(target[:, 0] * 10 + target[:, 1])
    local = np.isin(10 * t + side, list(codes))
    opposite = np.isin(10 * t - side, list(codes))
    cur = pnl(px, fees, rates, t, side, h)
    late = pnl(px, fees, rates, t + WEEK, side, h)
    return pd.DataFrame(
        dict(
            minute=t,
            side=side,
            local=local.astype(int),
            opposite=opposite.astype(int),
            gross=cur[:, 0],
            impact=cur[:, 1],
            fee=cur[:, 2],
            funding=cur[:, 3],
            net=cur[:, 4],
            week=late[:, 4],
            difference=cur[:, 4] - late[:, 4],
        )
    )


def events():
    data = []
    for c in ("BTC", "ETH"):
        for v in ("USDT", "USDC", "Bybit"):
            sig, px, fees, rates = inputs(c, v)
            if v == "USDT":
                parent = sig
            print(c, v, "signals", len(sig), flush=True)
            for name, stream in [("native", sig), ("binance", parent)]:
                if v == "USDT" and name == "binance":
                    continue
                for horizon in (240, 60):
                    z = evaluate(stream, sig, px, fees, rates, horizon)
                    data.append(z.assign(asset=c, venue=v, origin=name, hold=horizon))
    full = pd.concat(data, ignore_index=True)
    keys = ["asset", "venue", "origin", "hold"]
    csv(full, T / "pivot_events.csv.gz")
    out = []
    split = (pd.Timestamp("2025-01-01").date() - FIRST).days
    for era, start, end in [
        ("all", 0, MINUTES // 1440),
        ("2024", 0, split),
        ("late", split, MINUTES // 1440),
    ]:
        period = full[(full.minute >= start * 1440) & (full.minute < end * 1440)]
        for block in (30, 90):
            w = weights(end - start, block)
            for key, g in period.groupby(keys):
                row = dict(
                    zip(keys, key),
                    era=era,
                    block=block,
                    events=len(g),
                    local=g.local.sum(),
                    opposite=g.opposite.sum(),
                    replications=B,
                    valid=g.net.count(),
                    pairs=g.difference.count(),
                    paired=g.net[g.difference.notna()].mean(),
                    placebo=g.week[g.difference.notna()].mean(),
                )
                for col in ("gross", "impact", "fee", "funding", "net", "difference"):
                    row[col] = g[col].mean()
                    if col in ("net", "difference"):
                        lo, hi, n = interval(g, col, start, w)
                        row[col + "_low"], row[col + "_high"], row[col + "_samples"] = (
                            lo,
                            hi,
                            n,
                        )
                out.append(row)
    summary = pd.DataFrame(out)
    csv(summary, T / "pivot_transfer.csv")
    print(
        summary.query('block==30 and hold==240 and era=="all"')[
            [
                "asset",
                "venue",
                "origin",
                "events",
                "local",
                "gross",
                "net",
                "difference",
                "difference_low",
                "difference_high",
            ]
        ]
        .round(2)
        .to_string(index=False)
    )


def interval(g, col, start, w):
    sample = g.loc[g[col].notna()]
    day = sample.minute.to_numpy() // 1440 - start
    n = np.bincount(day, minlength=w.shape[1])
    total = np.bincount(day, weights=sample[col], minlength=w.shape[1])
    counts = w @ n
    values = (w @ total)[counts > 0] / counts[counts > 0]
    return (
        (*np.quantile(values, [0.025, 0.975]), len(values))
        if len(values)
        else (np.nan, np.nan, 0)
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("part", nargs="+", choices=["accounts", "events"])
    for part in cli.parse_args().part:
        {"accounts": accounts, "events": events}[part]()
