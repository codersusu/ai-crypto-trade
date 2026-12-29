"""Recheck signs from Shen, Urquhart & Wang (2022), equations 7 and 8.

The original setting is BTC/USD spot. We report the close-to-close
observation separately from a delayed and capacity-limited perp trade.
"""

from __future__ import annotations

import argparse
from datetime import date
import numpy as np
import pandas as pd
import exchange_calendars as xc

from market import csv, load
from public_data import D0, D1, T
from close_data import BEGIN, read
from execution import grid, replay
from ledger import verify
from research import stat
from recipes import W, Signals
from venue_data import VENUES, COINS, JAN, venue_grid, load as venue_market
from venues import cases
from uncertainty import logret, weights, inference

CLOCKS = ("EST", "NY")
CLOCK_ZONE = {"EST": "Etc/GMT+5", "NY": "America/New_York"}
LABELS = ("ONFH", "SLH", "BOTH", "LONG")
FIX = date(2024, 8, 1)
VALID = date(2024, 1, 1)
LATE = date(2025, 1, 1)
MODES = (
    "standard",
    "gross",
    "fee_only",
    "stress",
    "wait10",
    "wait120",
    "no_size_limit",
    "worst_print",
)


def minutes(left, right, clock):
    """Integer UTC minute offsets of the chosen local calendar times."""
    origin = pd.Timestamp(left, tz="UTC")
    days = pd.date_range(
        pd.Timestamp(left) - pd.Timedelta(days=1), right, inclusive="left"
    )

    def at(hour, minute):
        v = (days + pd.Timedelta(hours=hour, minutes=minute)).tz_localize(
            CLOCK_ZONE[clock]
        )
        return np.asarray(((v - origin) // pd.Timedelta(minutes=1)), dtype="i8")

    close = at(17, 0)
    return dict(
        yesterday=close[:-1],
        early=at(9, 30)[1:],
        previous=close[1:] - 60,
        trade=close[1:] - 30,
        end=close[1:],
    )


def signs(yesterday, early, previous, trade):
    def sign(a, b, flip=False):
        known = np.isfinite(a) & np.isfinite(b) & (a > 0) & (b > 0)
        return np.where(known, np.where(b < a if flip else b > a, 1, -1), 0)

    on = sign(yesterday, early)
    late = sign(previous, trade, True)
    return dict(
        ONFH=on, SLH=late, BOTH=np.where(on == late, on, 0), LONG=np.ones_like(on)
    )


def prices(x, lookup, warm, bar):
    # Volume and price checks concern only the specific completed half hour.
    previous = {}
    for key, v in lookup.items():
        assert (v % bar == 0).all()
        pos = v // bar + warm
        assert pos.min() >= 30 // bar and pos.max() <= len(x)
        window = pos[:, None] - np.arange(1, 30 // bar + 1)
        volume = x[window, 4].sum(axis=1)
        previous[key] = np.where(volume > 0, x[pos - 1, 3], np.nan)
    return previous


def rules(p):
    return signs(p["yesterday"], p["early"], p["previous"], p["trade"])


def response(p, d, first, stop):
    r = (p["end"] / p["trade"] - 1) * 1e4
    s = d[first:stop]
    z = r[first:stop]
    material = (s != 0) & np.isfinite(z)
    y = s[material] * z[material]
    return dict(
        days=len(s),
        pairs=int(np.isfinite(z).sum()),
        signals=int((s != 0).sum()),
        settled=len(y),
        unpriced=((s != 0) & ~np.isfinite(z)).sum(),
        gross_bp=np.mean(y) if len(y) else np.nan,
        median_bp=np.median(y) if len(y) else np.nan,
        hit=np.mean(y > 0) if len(y) else np.nan,
        sum_bp=y.sum(),
        positive=int(np.sum(y > 0)),
        outside_top5_bp=np.sort(y)[:-5].sum() / max(1, len(y) - 5)
        if len(y) > 5
        else np.nan,
    )


def spot():
    x = read()
    logs = []
    for clock in CLOCKS:
        v = minutes(BEGIN, D1, clock)
        p = prices(x, v, 48, 30)
        for rule, d in rules(p).items():
            for a, b, tag in [
                (BEGIN, D0, "original"),
                (D0, D1, "new"),
                (LATE, D1, "late"),
            ] + [
                (date(y, 1, 1), min(date(y + 1, 1, 1), D1), str(y))
                for y in range(BEGIN.year, D1.year + 1)
            ]:
                logs.append(
                    dict(
                        clock=clock,
                        rule=rule,
                        start=a,
                        stop=b,
                        period=tag,
                        **response(p, d, (a - BEGIN).days, (b - BEGIN).days),
                    )
                )
    csv(pd.DataFrame(logs), T / "closing_spot.csv")


def ticket(stamp, side, duration):
    choose = side != 0
    q = np.zeros((choose.sum(), 7))
    q[:, 0] = stamp[choose]
    q[:, 1] = side[choose]
    end = (q[:, 0] + duration).astype("i4")
    return Signals(q, end, end)


def fixing(x, left, right):
    # Only full NYSE sessions with a scheduled 16:00 close.
    cal = xc.get_calendar("XNYS", start="2019-01-01", end="2026-12-31").schedule
    v = cal[(cal.index >= pd.Timestamp(left)) & (cal.index < pd.Timestamp(right))]
    a = v.close.dt.tz_convert("America/New_York")
    k = (a.dt.hour == 16) & (a.dt.minute == 0)
    v = v[k]
    base = pd.Timestamp(left, tz="UTC")
    end = ((v.close - base) // pd.Timedelta(minutes=1)).to_numpy()
    start = ((v.open - base) // pd.Timedelta(minutes=1)).to_numpy()
    assert (end - start == 390).all()
    mid = end - 60
    assert min(start) >= 0 and max(end) + 60 < len(x) - W
    o = x[W + start, 0]
    px = x[W + mid - 1, 3]
    c = x[W + end - 1, 3]

    def order(a, b):
        return np.where((a > 0) & (b > 0), np.sign(b - a), 0)

    return {
        "FIX_PUSH": ticket(mid, order(o, px), 60),
        "FIX_FADE": ticket(end, -order(px, c), 60),
    }


def periods(venue, fix):
    if venue != "USDT":
        return {"common": (JAN, D1)}
    if fix:
        return {
            "before": (D0, FIX),
            "joint": (FIX, D1),
            "late": (LATE, D1),
            "common": (JAN, D1),
        }
    return {
        "whole": (D0, D1),
        "early": (D0, VALID),
        "validation": (VALID, LATE),
        "late": (LATE, D1),
        "common": (JAN, D1),
    }


def inspect(c, venue):
    if venue == "USDT":
        base = D0
        m = load(c + "USDT", collect_seconds=True, rebuild=False)
        y = grid(m)
    else:
        base = JAN
        m = venue_market(c, venue)
        y = venue_grid(m, venue)
    assert m.days == (D1 - base).days
    forms = {}
    paper = []
    for clock in CLOCKS:
        v = minutes(base, D1, clock)
        p = prices(m.bars, v, W, 1)
        for rule, sgn in rules(p).items():
            forms[(clock, rule)] = ticket(v["trade"], sgn, 30)
            for tag, (a, b) in periods(venue, False).items():
                paper.append(
                    dict(
                        asset=c,
                        venue=venue,
                        clock=clock,
                        rule=rule,
                        period=tag,
                        **response(p, sgn, (a - base).days, (b - base).days),
                    )
                )
    for rule, book in fixing(m.bars, base, D1).items():
        forms[("ETF", rule)] = book
    results = []
    validation = []
    paths = []
    for (clock, rule), book in forms.items():
        duration = 60 if clock == "ETF" else 30
        for period, (a, b) in periods(venue, clock == "ETF").items():
            for scenario in MODES:
                case = cases(venue)[scenario]
                d, r, f = replay(
                    book, m.seconds, y, case, (a - base).days, (b - base).days
                )
                info = dict(
                    asset=c,
                    venue=venue,
                    clock=clock,
                    rule=rule,
                    period=period,
                    scenario=scenario,
                )
                assert (r.close_request - r.entry == duration * 60).all()
                verify_data = verify(d, r, f, case, y, m.seconds)
                metrics = stat(d, r)
                metrics.update(start=str(a), stop=str(b))
                results.append(dict(**info, **metrics))
                validation.append(dict(**info, **verify_data))
                if scenario == "standard" and period in ("late", "common"):
                    paths.append(
                        d.assign(**info, date=pd.date_range(a, b, inclusive="left"))
                    )
    return dict(
        paper=pd.DataFrame(paper),
        accounts=pd.DataFrame(results),
        ledger=pd.DataFrame(validation),
        daily=pd.concat(paths, ignore_index=True),
    )


def run(venue):
    sub = [inspect(c, venue) for c in COINS]
    for key in sub[0]:
        table = pd.concat([z[key] for z in sub], ignore_index=True)
        csv(table, T / ("closing_" + venue.lower() + "_" + key + ".csv.gz"))
        if venue == "USDT" and key == "daily":
            nav = table[(table.period == "late") & (table.rule != "LONG")].pivot(
                index="date", columns=["asset", "clock", "rule"], values="nav"
            )
            assert nav.shape == (699, 16)
            conf = []
            for block in (30, 90):
                ci = inference(
                    logret(nav.to_numpy()), 365, block, weights(len(nav), block)
                )
                ci[["asset", "clock", "rule"]] = nav.columns.to_frame(index=False)
                conf.append(ci)
            csv(pd.concat(conf), T / "closing_uncertainty.csv")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("venue", choices=["spot", *VENUES])
    name = p.parse_args().venue
    if name == "spot":
        spot()
    else:
        run(name)
