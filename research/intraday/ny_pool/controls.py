"""Additional timing and ex-ante extreme range controls registered after the first read."""

import argparse

import numpy as np
import pandas as pd

from account import CASES, Book
from base import CAL, HOURS, OUT, PERIODS, SRC, N, read, save
from uncertainty import draw

CLOCKS = {"wknd10": (True, 10), "wd06": (False, 6), "wd02": (False, 2)}
WHICH = ["B2", "B36", "U36"]


def decisions(x):
    # Independent implementation of the raw top-absolute and maturity screens.
    scale = np.full(len(x), np.nan)
    for _, g in x[x.ret.notna()].groupby("symbol"):
        relative = g.oid.to_numpy() // N
        med = g.ret.abs().shift(1).rolling(20).median().to_numpy()
        if len(g) > 20:
            med[20:][(relative[20:] - relative[:-20]) > 40] = np.nan
        scale[g.oid] = med
    amp = x.ret.abs().to_numpy().reshape(-1, N)
    ok = amp >= 0.006
    mat = scale.reshape(-1, N)
    row = np.arange(len(amp)) * N

    def choose(mask):
        best = np.where(mask, amp, -np.inf).argmax(1)
        return np.where(mask.any(1), row + best, -1)

    pair = (np.arange(N) < 2) & np.isfinite(amp[:, :2]).all(1)[:, None] & ok
    p = pd.DataFrame(dict(B2=choose(pair), B36=choose(ok), U36=choose(ok & (mat > 0))))
    return pd.DataFrame(dict(scale=scale)), p


def generate(label, weekend, hour):
    from extract import bars, notices, tape
    from market import build

    z, r = bars.calendar()
    d = np.flatnonzero((CAL.weekday >= 5) == weekend)
    time = (
        (CAL[d] + pd.Timedelta(hours=hour))
        .tz_localize("America/New_York")
        .tz_convert("UTC")
    )
    t = np.repeat(time.hour * 60, N).to_numpy()
    a = r[d]
    s = z.symbol.to_numpy()[a]
    order = np.argsort(
        np.select([s == "BTC", s == "ETH"], [-2, -1], default=0), axis=1, kind="stable"
    )
    row = np.take_along_axis(a, order, axis=1).ravel()
    rank = order.ravel() + 1
    d = np.repeat(d, N)
    m, _ = tape()
    a = m[row[:, None], t[:, None] - np.arange(35, 0, -1)]
    valid = np.isfinite(a).all(2) & (a[:, :, 3] > 0) & (a[:, :, 2] > 0)
    ratio = np.where(valid.all(1), a[:, -1, 2] / a[:, 4, 2] - 1, np.nan)
    allowed = notices.eligible(np.ones((len(CAL) * 96, N), dtype="i1"), 480)[
        96 * d + t // 15, rank - 1
    ].astype(bool)
    terminal = notices.exchange_times(z)[row, 1].astype("i8") - d * 1440 - t
    step = bars.panel("step")[row - 1, 0]
    x = pd.DataFrame(
        dict(
            oid=np.arange(len(d)),
            date=CAL[d].strftime("%Y-%m-%d"),
            day=d,
            t=t,
            row=row,
            rank=rank,
            pool=np.arange(len(d)) % N + 1,
            symbol=z.symbol.to_numpy()[row],
            step=step,
            allowed=allowed,
            terminal=np.where(terminal < 1440, terminal, 9999),
            start=a[:, 4, 2],
            close=a[:, -1, 2],
            bars=valid.sum(1),
            ret=ratio,
        )
    )
    assert x.symbol.iloc[::36].eq("BTC").all() and x.symbol.iloc[1::36].eq("ETH").all()
    save(x, SRC / (label + ".csv.gz"))
    _, p = decisions(x)
    ids = np.unique(p.to_numpy())
    cut = x.loc[ids[ids >= 0]].copy()
    print(
        label,
        len(cut),
        "blocked",
        sum(~cut.allowed),
        "unavailable steps",
        cut.step.isna().sum(),
        flush=True,
    )
    assert cut.step.notna().all()
    build(cut, label)


def ranges(b):
    from extract import bars

    x = b.selected
    flow = bars.panel("flow")
    records = []
    for sel in np.array_split(np.arange(len(x)), 40):
        y = x.iloc[sel]
        tt = y.t.to_numpy()[:, None] // 5 - np.arange(288, 0, -1)
        z = flow[y.row.to_numpy()[:, None] + tt // 288, tt % 288]
        low = z[:, :, bars.LOW].min(1)
        high = z[:, :, bars.HIGH].max(1)
        records.append(
            pd.DataFrame(
                dict(
                    oid=y.oid,
                    prior_high=high,
                    prior_low=low,
                    ratio=high / low,
                    active=z[:, :, bars.ACTIVE].sum(1),
                )
            )
        )
    save(pd.concat(records), SRC / "risk_day.csv.gz")


def run(export):
    base = Book()
    feat, p = decisions(base.x)
    assert (p == base.picks[WHICH]).all().all() and np.allclose(
        feat.scale, base.feat.scale, equal_nan=True
    )
    if export:
        ranges(base)
    risk = read("risk_day", SRC)
    idx = risk.oid[risk.ratio < 2].to_numpy()
    rows = []
    for name in ["normal", "range", *CLOCKS]:
        b = base
        if name in CLOCKS:
            if export:
                generate(name, *CLOCKS[name])
            x = read(name, SRC)
            feat, p = decisions(x)
            b = Book(override=(x, feat, p, SRC / (name + ".npz")))
        for k in WHICH if name != "range" else base.picks.columns:
            for case in ["base", "joint", "severe"]:
                for h in HOURS:
                    for period in PERIODS:
                        ids = b.select(k, period)
                        if name == "range":
                            ids = ids[np.isin(ids, idx)]
                        path = b.path(ids, h, CASES[case])
                        stats = b.summary(ids, path, period)
                        extra = {}
                        if (
                            case == "base"
                            and name != "normal"
                            and not stats["bankrupt"]
                        ):
                            orig = base.select(k, period)
                            delta = base.daily(
                                orig, base.path(orig, h), period
                            ) - b.daily(ids, path, period)
                            ci = draw(delta, 90, n=5000)
                            lwr, upr = np.expm1(np.quantile(ci, [0.025, 0.975]) * 365)
                            extra = dict(
                                ann_ratio=np.expm1(delta.mean() * 365), lo=lwr, hi=upr
                            )
                        rows.append(
                            dict(
                                clock=name,
                                rule=k,
                                case=case,
                                hours=h,
                                period=period,
                                **stats,
                                **extra,
                            )
                        )
        print("done", name, flush=True)
    save(pd.DataFrame(rows), OUT / "controls.csv.gz")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--export", action="store_true")
    run(p.parse_args().export)
