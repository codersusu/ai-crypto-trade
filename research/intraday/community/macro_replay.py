"""Completed-bar CPI and FOMC rules. Each account sees one event family."""

from __future__ import annotations
from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo
import csv as stdcsv
import gc
import numpy as np
import pandas as pd

from recipes import W, Signals
from market import load, csv
from public_data import D0, D1, T, SRC
from execution import CASES, grid, replay
from ledger import verify
from research import stat
from uncertainty import inference, weights, logret

NY = ZoneInfo("America/New_York")
END = (D1 - D0).days
AFTER = {"CPI": (date(2022, 11, 11) - D0).days, "FOMC": (date(2023, 6, 15) - D0).days}
PERIODS = {"whole": 0, "after": None}
SCENES = ("standard", "gross", "fee_only", "stress", "wait10", "wait120", "worst_print")
HOLD = (60, 15, 240)
KEYS = ["asset", "kind", "rule", "clock", "hold", "period"]


def release_clock(r, earlier):
    t = datetime.fromisoformat(r["utc"]).astimezone(NY)
    assert t.isoformat() == r["local"] and t.date().isoformat() == r["day"]
    # Offset the local date, never subtract 168 hours from the UTC timestamp.
    at = t - timedelta(days=7 if earlier else 0)
    assert t.hour == at.hour and at.second == 0
    return (
        (at.date() - D0).days * 1440 + at.astimezone(timezone.utc).hour * 60 + at.minute
    )


def reaction(bars, first, n):
    data = bars[first : first + n]
    if (
        len(data) != n
        or not np.isfinite(data[:, :5]).all()
        or not (data[:, 4] > 0).all()
    ):
        return np.nan, np.nan, 0
    return data[0, 0], data[-1, 3], int(np.sign(data[-1, 3] - data[0, 0]))


def directions(bars, n, kind, paused):
    if kind == "CPI":
        for tag, width, offset in (("FIRST", 1, 1), ("WAIT", 1, 60), ("HOUR", 60, 60)):
            a, b, side = reaction(bars, n, width)
            for name, mul in (("FOLLOW", 1), ("FADE", -1)):
                yield f"CPI_{tag}_{name}", width, offset, a, b, mul * side
    elif kind == "FOMC":
        a, b, side = reaction(bars, n, 15)
        if paused is not None:
            yield "FED_PAUSE", 15, 15, a, b, -int(paused and side == 1)
        yield "FED_UP", 15, 15, a, b, -int(side == 1)
        yield "FED_FADE", 15, 15, a, b, -side
        yield "FED_FOLLOW", 15, 15, a, b, side
    else:
        raise ValueError(kind)


def calendar():
    with (SRC / "macro_calendar.csv").open() as f:
        rows = list(stdcsv.DictReader(f))
    assert rows[0]["day"] == "2020-12-16" and len(rows) == 118
    return rows[1:]


def decisions(asset, bars, rows):
    for r in rows:
        kind = r["kind"]
        for earlier in (False, True):
            n = release_clock(r, earlier)
            assert n >= 0 and n + 305 < len(bars)
            paused = None
            if kind == "FOMC" and not earlier:
                assert r["unchanged"] in ("True", "False")
                paused = r["unchanged"] == "True"
            for rule, width, offset, a, b, side in directions(bars, n, kind, paused):
                yield dict(
                    asset=asset,
                    kind=kind,
                    rule=rule,
                    clock="prior" if earlier else "release",
                    event_date=r["day"],
                    anchor=n,
                    watch=width,
                    minute=n + offset,
                    open=a,
                    close=b,
                    side=side,
                )


def schedule(x, h):
    q = x.loc[x.side != 0].sort_values("minute")
    assert q.minute.is_unique
    z = np.zeros((len(q), 7), dtype="f8")
    z[:, 0] = q.minute
    z[:, 1] = q.side
    leave = (z[:, 0] + h).astype("i4")
    assert np.all(np.diff(leave) > h)
    return Signals(z, leave, leave.copy())


def simulate(asset):
    m = load(asset + "USDT", collect_seconds=True, rebuild=False)
    z = pd.DataFrame(decisions(asset, m.bars[W:], calendar()))
    y = grid(m)
    seconds = m.seconds
    del m
    gc.collect()
    print(asset, "ready", len(z), flush=True)
    daily, orders, results, verified = [], [], [], []
    for (kind, rule, clock), events in z.groupby(["kind", "rule", "clock"]):
        for h in HOLD:
            sig = schedule(events, h)
            for period in PERIODS:
                start = 0 if period == "whole" else AFTER[kind]
                meta = dict(
                    asset=asset,
                    kind=kind,
                    rule=rule,
                    clock=clock,
                    hold=h,
                    period=period,
                )
                for case in SCENES:
                    config = CASES[case]
                    d, r, f = replay(sig, seconds, y, config, start, END)
                    check = verify(d, r, f, config, y, seconds)
                    verified.append(dict(**meta, scenario=case, **check))
                    measure = stat(d, r)
                    # These sparse samples are not a basis for a CAGR extrapolation.
                    for k in ("cagr", "gap50", "gap100", "sharpe"):
                        measure.pop(k, None)
                    pl = r.after - r.before
                    results.append(
                        dict(
                            **meta,
                            scenario=case,
                            **measure,
                            outside_best=pl.sum() - pl.max() if len(pl) else 0.0,
                            events=int((events.minute >= start * 1440).sum()),
                        )
                    )
                    assert set(r.minute) <= set(events.loc[events.side != 0, "minute"])
                    if len(r):
                        assert (r.entry == r.minute * 60 + config.delay).all()
                        assert (r.exit >= r.entry + 60 * h).all()
                    if case == "standard":
                        daily.append(
                            d[["nav", "stress", "entries"]].reset_index().assign(**meta)
                        )
                        if len(r):
                            orders.append(r.assign(**meta))
        print(asset, rule, clock, len(results), flush=True)
    return (
        z,
        pd.DataFrame(results),
        pd.DataFrame(verified),
        pd.concat(daily, ignore_index=True),
        pd.concat(orders, ignore_index=True),
    )


def bands(daily):
    result = []
    for (kind, period), x in daily.groupby(["kind", "period"]):
        keys = ["asset", "rule", "clock", "hold"]
        d = x.pivot(index="day", columns=keys, values="nav").sort_index()
        assert len(d) == END - (AFTER[kind] if period == "after" else 0)
        returns = pd.DataFrame(logret(d.to_numpy()), columns=d.columns)
        series, meta = [], []
        for asset, rule, clock, h in d.columns:
            if clock != "release":
                continue
            peer = "FED_UP" if rule == "FED_PAUSE" else rule
            base = returns[(asset, rule, "release", h)]
            prior = returns[(asset, peer, "prior", h)]
            for against, change in (("cash", base), ("prior", base - prior)):
                series.append(change)
                meta.append(
                    dict(
                        kind=kind,
                        period=period,
                        asset=asset,
                        rule=rule,
                        hold=h,
                        against=against,
                    )
                )
        for block in (30, 90):
            table = inference(
                np.column_stack(series), len(d), block, weights(len(d), block)
            )
            result.append(pd.concat([pd.DataFrame(meta), table], axis=1))
    return pd.concat(result, ignore_index=True)


def main():
    data = []
    for asset in ("BTC", "ETH"):
        data.append(simulate(asset))
        gc.collect()
    tables = [pd.concat(t, ignore_index=True) for t in zip(*data, strict=True)]
    assert len(tables[1]) == 2 * 19 * len(HOLD) * len(PERIODS) * len(SCENES)
    for name, value in zip(
        ["signals", "performance", "accounting", "daily", "tickets"],
        tables,
        strict=True,
    ):
        csv(value, T / f"macro_{name}.csv.gz")
    csv(bands(tables[3]), T / "macro_bands.csv.gz")


if __name__ == "__main__":
    main()
