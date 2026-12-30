"""Independent same-side fill, cash and one-minute drawdown checks.

Uses clean signed prints rather than the precomputed Slice.take price. No
optimization. Every account is checked at its actual, varying trade size.
"""

import math

import numpy as np
import pandas as pd

from account import Book
from base import CAL, HOURS, OUT, SRC, START_CASH, read, save
from cash_check import trace


def mark_streams(base):
    with np.load(SRC / "minute_mark.npz") as a:
        assert np.array_equal(a["oid"], base.oid)
        vals = np.cumsum(a["changes"], axis=0) / 1e8
        last = a["offsets"][1:]
    marks = {}
    for i, oid in enumerate(base.oid):
        n = (base.hours[i + 1] - base.hours[i]) * 60
        marks[oid] = vals[last[i] - n : last[i]]
    with np.load(SRC / "extra_marks.npz") as a:
        v = np.cumsum(a["changes"], axis=0) / 1e8
        for oid, begin, end in zip(a["oid"], a["offsets"][:-1], a["offsets"][1:]):
            marks[oid] = np.vstack([marks[oid], v[begin:end]])
    return marks


def printed(raw, lag):
    def take(oid, h, limit, step):
        rows = raw[oid, h]
        j = rows["offset"].searchsorted(lag)
        prices = rows["price"][j:]
        qty = rows["qty"][j:]
        if not len(qty) or limit <= 0:
            return 0, 0.0
        cumulative = np.cumsum(qty)
        count = min(limit, math.floor(cumulative[-1] * 0.01 / step + 1e-10))
        if not count:
            return 0, 0.0
        used = np.diff(np.minimum(cumulative, count * step / 0.01), prepend=0.0)
        return count, float((used * prices).sum() / used.sum())

    return take


def risk_summary(z):
    out = {}
    for name, pref in [("range", ""), ("minute", "close_")]:
        peaks = np.maximum.accumulate(np.r_[START_CASH, z[pref + "high"]])[:-1]
        dd = np.maximum(
            1 - z[pref + "low"].to_numpy() / peaks,
            z["inside" if not pref else "inside_close"].to_numpy(),
        )
        day = z.iloc[dd.argmax()]
        out[name + "_dd"] = dd.max()
        out[name + "_low"] = day.date
        out[name + "_asset"] = day.symbol
    return out


def checks():
    ob = Book()
    args = (ob.x, ob.feat, ob.picks[["U36", "B36"]])
    base = Book(override=(*args, SRC / "tape_market.npz"))
    active = Book(override=(*args, SRC / "direction_market.npz"))
    marks = mark_streams(base)
    assert np.array_equal(base.oid, active.oid)
    assert all(
        len(marks[k]) >= n for k, n in zip(active.oid, np.diff(active.hours) * 60)
    )
    with np.load(SRC / "expanded_slices.npz") as z:
        raw = {(i, h): z[f"{i}_h{h}"] for i in active.oid for h in (0, *HOURS)}
    outcomes = []
    for mode in ("tape", "wide", "direction"):
        m = active if mode == "direction" else base
        share = 0.001 if mode == "tape" else 0.01
        source = read(mode + "_ledger")
        for (rule, h, lag), g in source.groupby(["rule", "hours", "lag"]):
            take = printed(raw, lag)
            checks = []
            errors = [0.0]
            for row in g.itertuples():
                oid = row.oid
                obs, exits, _ = trace(
                    m, oid, h, row.before, marks[oid], take=take, share=share
                )
                if obs is None:
                    assert row.status != 0 and row.after == row.before
                    continue
                assert row.status == 0 and obs["qty"] == row.step * row.lots
                first = exits[0][1] if exits[0][0] == 60 * h + 1 else 0
                assert first == row.first_exit_lots
                assert abs(max(0, obs["end_min"] - 60 * h - 1) - row.wait) < 1e-8
                for field in ("entry", "exit", "net", "funding", "after"):
                    errors.append(abs(getattr(row, field) - obs[field]))
                checks.append(dict(date=row.date, symbol=row.symbol, **obs))
            assert max(errors) < 1e-6, (mode, rule, h, lag, max(errors))
            z = pd.DataFrame(checks)
            av = z.margin.idxmin()
            cash = (
                pd.Series(g.after.to_numpy(), index=pd.to_datetime(g.date))
                .reindex(CAL)
                .ffill()
                .fillna(START_CASH)
            )
            peaks = np.maximum(cash.cummax(), START_CASH)
            below = cash < peaks
            spells = below.groupby((~below).cumsum()).sum()
            year = cash / cash.shift(365, fill_value=START_CASH) - 1
            year = year.iloc[364:]
            outcomes.append(
                dict(
                    mode=mode,
                    rule=rule,
                    hours=h,
                    lag=lag,
                    count=len(z),
                    max_error=max(errors),
                    min_equity=z.equity_min.min(),
                    margin=z.margin.min(),
                    margin_day=z.loc[av, "date"],
                    margin_asset=z.loc[av, "symbol"],
                    longest_underwater_days=int(spells.max()),
                    loss_365_ratio=(year < 0).mean(),
                    median_365=year.median(),
                    worst_365=year.min(),
                    worst_end=str(year.idxmin().date()),
                    **risk_summary(z),
                )
            )
        print("checked", mode, len(source), flush=True)
    save(pd.DataFrame(outcomes), OUT / "ticket_risk.csv")


if __name__ == "__main__":
    checks()
