"""Translate the first-crossing event study into fixed-stake accounts.

Prior quantities and rounded-up clocks are unchanged. Calendar-day limits
use only completed trades and the previous close of overnight positions.
"""

from __future__ import annotations

from collections import Counter
from datetime import date
import numpy as np
import pandas as pd

from cascade_data import D0, PERIODS
from cascade_first import SUB, arrivals, Account
from first_data import eligible, prices
from first_replay import settlement
from market import csv
from public_data import T

DAY = 86400
FLASH = (date(2025, 10, 10) - D0).days
# single-side fee and execution impact, basis points
SCENES = {
    "net": (5, 3),
    "fee_only": (5, 0),
    "frictionless": (0, 0),
    "stress": (5, 7),
    "adverse": (5, 3),
}


def schedules():
    """Match the most adverse entry in the same second to the original replay."""
    signals = eligible(False)
    frames = []
    for g, t, y in prices(signals):
        for lag, seconds in arrivals(g).items():
            idx = np.searchsorted(t, seconds)
            assert np.array_equal(t[idx], seconds)
            p = y[idx]
            frames.append(
                pd.DataFrame(
                    dict(
                        event=g.event,
                        lag=lag,
                        stamp=g.stamp,
                        row=g.row.astype(int),
                        entry=seconds,
                        reference=p[:, 0],
                        worst=np.where(g.side == 1, p[:, 1], p[:, 2]),
                    )
                )
            )
    events = pd.read_parquet(SUB / "results_alt.parquet")
    assert set(events.status) <= {"thin", "empty", "roundtrip"}
    sched = pd.concat(frames, ignore_index=True)
    data = events.merge(sched, on=["event", "lag"], how="left", validate="m:1")
    assert len(data) == len(sched) * 2
    assert (data.px == data.reference).all()
    assert ((data.worst - data.px) * data.side >= -1e-10).all()
    data["done"] = data.entry + np.where(
        data.entered, 60 * data.hold + data.exit_wait, 0
    ).astype("i8")
    assert (data.done >= data.entry).all()
    return data.sort_values(["entry", "stamp", "symbol"], kind="stable")


def funding_parts(a, x):
    """Through yesterday's close for overnight marks, losses for intrabar stress.

    Fractional reductions are already in the terminal P&L. Using all the
    original units on negative settlements only bounds the stress charge.
    """
    overnight = np.zeros(len(x))
    losses = np.zeros(len(x))
    for k, r in enumerate(x.itertuples()):
        if not r.entered:
            continue
        midnight = (r.entry // DAY + 1) * DAY
        units = r.filled / r.px
        if midnight <= r.done:
            part, _, _ = settlement(a, r.row, r.day, r.entry, midnight - 1, 1, [(0, 1)])
            assert np.isfinite(part)
            overnight[k] = r.side * units * part
        for h in range(r.entry // 3600, r.done // 3600 + 1):
            j = r.row + h // 24 - r.day
            rate, offset = a.fund[j, h % 24]
            if not np.isfinite(rate):
                continue
            t = h * 3600 + int(offset // 1000)
            if r.entry < t <= r.done:
                px = a.direct[j, h % 24]
                assert px > 0
                losses[k] += min(0.0, -r.side * rate * units * px)
                if midnight <= r.done and t < midnight:
                    # An earlier partial sale cannot precede this settlement.
                    assert t <= r.entry + 60 * r.hold
        assert losses[k] <= r.filled * r.funding / 1e4 + 1e-7
    return overnight, losses


def marks(a, x):
    first = x.entry.to_numpy() // 300
    last = x.done.to_numpy() // 300
    n = np.where(x.entered, last - first + 1, 0)
    idx = np.repeat(np.arange(len(x)), n)
    block = np.arange(len(idx)) + np.repeat(first - n.cumsum() + n, n)
    row = x.row.to_numpy()[idx] + block // 288 - x.day.to_numpy()[idx]
    assert np.array_equal(block // 288, a.info[row, 0])
    assert np.array_equal(a.info[x.row.to_numpy()[idx], 1], a.info[row, 1])
    v = a.mark[row, block % 288]
    assert (v > 0).all() and (v[:, 1] >= v[:, 2]).all(), (
        "missing mark or corrupt bounds"
    )
    carry, loss = funding_parts(a, x)
    cross = (block % 288 == 287) & (block < last[idx])
    overnight = np.zeros(len(x))
    assert np.array_equal(idx[cross], np.flatnonzero(first // 288 < last // 288))
    overnight[idx[cross]] = v[cross, 3]
    return (block, idx, v, overnight, carry, loss)


def allocate(symbol, entry, done, filled, profit, open_mark, start, end, cap=8):
    """Process in request order. No same-second re-use of an order's slot."""
    assert all(t <= s for t, s in zip(entry, entry[1:]))
    assert (
        len(symbol)
        == len(entry)
        == len(done)
        == len(filled)
        == len(profit)
        == len(open_mark)
    )
    assert len(entry) == 0 or (entry[0] >= start * DAY and max(done) < end * DAY)
    count = Counter()
    admitted = np.zeros(len(symbol), bool)
    peak = 0
    positions = []
    cash = 1000.0
    index = 0
    balance = []
    for d in range(start, end):
        prior = balance[-1] if balance else cash
        enabled = min(cash, prior) >= 800
        count["paused_days"] += int(not enabled)
        while index < len(entry) and entry[index] < (d + 1) * DAY:
            i = index
            index += 1
            keep = []
            for j in positions:
                if done[j] < entry[i]:
                    cash += profit[j]
                else:
                    keep.append(j)
            positions = keep
            if not enabled:
                count["paused"] += 1
            elif any(symbol[j] == symbol[i] for j in positions):
                count["busy"] += 1
            elif len(positions) >= cap:
                count["full"] += 1
            else:
                positions.append(i)
                peak = max(peak, len(positions))
                if filled[i]:
                    admitted[i] = True
                else:
                    count["empty"] += 1
        keep = []
        for j in positions:
            if done[j] < (d + 1) * DAY:
                cash += profit[j]
            else:
                keep.append(j)
        positions = keep
        balance.append(cash + sum(open_mark[j] for j in positions))
    assert (
        index == len(symbol)
        and not positions
        and np.isclose(cash, 1000 + profit[admitted].sum())
    )
    assert (
        len(symbol)
        == sum(count[k] for k in ("empty", "paused", "busy", "full")) + admitted.sum()
    )
    return admitted, np.asarray(balance), count, peak


def bounds(paid, first, final, entry, costs, volume, pnl, mask, block, idx, mark, loss):
    """Five-minute adverse envelope. High and low can be non-simultaneous."""
    size = (final - first) * 288
    sel = mask[idx]
    b = block[sel] - first * 288
    rows = idx[sel]
    base = entry[rows]
    qty = volume[rows]
    signed_lo = np.where(qty > 0, mark[sel, 2], mark[sel, 1])
    signed_hi = np.where(qty > 0, mark[sel, 1], mark[sel, 2])
    low = np.minimum.reduce(
        [
            (signed_lo - base) * qty - costs[rows] + loss[rows],
            np.zeros(len(rows)),
            pnl[rows],
        ]
    )
    high = np.maximum.reduce(
        [
            (signed_hi - base) * qty - costs[rows] + paid[rows],
            np.zeros(len(rows)),
            pnl[rows],
        ]
    )
    bottom = np.bincount(b, weights=low, minlength=size)
    top = np.bincount(b, weights=high, minlength=size)
    exposure = np.bincount(b, weights=np.abs(qty) * mark[sel, 1], minlength=size)
    return bottom, top, exposure


def path(a, data, lag, hold, period, start, end):
    x = data[
        (data.stamp >= start * DAY * 1000)
        & (data.stamp < (end * DAY - 5 * 3600) * 1000)
    ].reset_index(drop=True)
    mask = x.entered.to_numpy()
    amount = x.filled.to_numpy()
    side = x.side.to_numpy()
    px = x.px.to_numpy()
    qty = side * np.divide(amount, px, out=np.zeros(len(x)), where=mask)
    symbol = x.symbol.to_list()
    t = x.entry.to_list()
    done = x.done.to_list()
    blocks, idx, mark, close, carry, loss = marks(a, x)
    exit_bin = x.done.to_numpy() // 300 - start * 288
    d = np.arange(start, end)
    for scenario, (fee, slip) in SCENES.items():
        opening = (x.worst.to_numpy() if scenario == "adverse" else px) * (
            1 + side * slip / 1e4
        )
        commission = opening * np.abs(qty) * fee / 1e4
        value = (close - opening) * qty - commission + carry
        pl = x[scenario].fillna(0).to_numpy() * amount / 1e4
        positive = x.funding.fillna(0).to_numpy() * amount / 1e4 - loss
        assert np.isfinite(pl).all() and (positive >= -1e-7).all()
        take, nav, c, peak = allocate(symbol, t, done, mask, pl, value, start, end)
        lower, upper, exp = bounds(
            positive,
            start,
            end,
            opening,
            commission,
            qty,
            pl,
            take,
            blocks,
            idx,
            mark,
            loss,
        )
        realized = np.bincount(exit_bin[take], weights=pl[take], minlength=len(lower))
        last = 1000 + np.r_[0.0, realized.cumsum()[:-1]]
        bottom = last + lower
        top = last + upper
        assert bottom.min() > 0 and (top >= bottom).all()
        assert np.all(bottom[287::288] <= nav + 1e-6) and np.all(
            top[287::288] >= nav - 1e-6
        )
        mult = exp / bottom
        draw = 1 - bottom / np.maximum.accumulate(top)
        changes = np.diff(nav, prepend=1000.0)
        gain = pl[take].sum()
        assert abs(nav[-1] - 1000 - gain) < 1e-7 and peak <= 8
        meta = dict(lag=lag, hold=hold, period=period, scenario=scenario)
        summary = dict(
            **meta,
            signals=len(x),
            unlimited=int(mask.sum()),
            unlimited_value=float(amount.sum()),
            unlimited_pnl=pl.sum(),
            weighted_bp=1e4 * pl.sum() / amount.sum(),
            equal_bp=x[scenario].mean(),
            paused_days=c["paused_days"],
            paused=c["paused"],
            busy=c["busy"],
            full=c["full"],
            empty=c["empty"],
            peak_slots=peak,
            entries=take.sum(),
            traded=amount[take].sum(),
            partial=x.partial.to_numpy()[take].sum(),
            funded=(x.funding.fillna(0).to_numpy() * amount)[take].sum() / 1e4,
            profitable=(pl[take] > 0).sum(),
            pnl=gain,
            final=nav[-1],
            stress=draw.max(),
            peak_mark=exp.max(),
            peak_ratio=mult.max(),
            worst=changes.min(),
            best=changes.max(),
            outside_best_day=gain - changes.max(),
            outside_top5=gain - np.sort(pl[take])[-5:].sum(),
            shock=changes[FLASH - start] if start <= FLASH < end else np.nan,
            cagr=(nav[-1] / 1000) ** (365 / len(nav)) - 1
            if len(nav) >= 365
            else np.nan,
        )
        daily = pd.DataFrame(
            dict(
                day=d,
                nav=nav,
                change=changes,
                entries=np.bincount(
                    x.entry.to_numpy()[take] // DAY - start, minlength=len(d)
                ),
                realized=realized.reshape(-1, 288).sum(1),
                low=bottom.reshape(-1, 288).min(1),
                high=top.reshape(-1, 288).max(1),
                stress=draw.reshape(-1, 288).max(1),
                exposure=exp.reshape(-1, 288).max(1),
                ratio=mult.reshape(-1, 288).max(1),
                **meta,
            )
        )
        orders = None
        if scenario == "net" and period == "whole":
            orders = x.loc[
                take,
                [
                    "lag",
                    "hold",
                    "event",
                    "symbol",
                    "side",
                    "day",
                    "entry",
                    "done",
                    "request",
                    "filled",
                    "partial",
                    "px",
                    "out",
                    "funding",
                    "net",
                ],
            ].copy()
            orders["profit"] = pl[take]
        yield summary, daily, orders


def main():
    a = Account()
    data = schedules()
    summary = []
    daily = []
    orders = []
    for (lag, hold), events in data.groupby(["lag", "hold"]):
        for period, (start, end) in PERIODS.items():
            for record, equity, filled in path(
                a, events, lag, hold, period, start, end
            ):
                summary.append(record)
                daily.append(equity)
                if filled is not None:
                    orders.append(filled)
        print(lag, hold, len(summary), flush=True)
    assert len(summary) == 150 and len(orders) == 10
    for label, table in (
        ("results", pd.DataFrame(summary)),
        ("daily", pd.concat(daily)),
        ("orders", pd.concat(orders)),
    ):
        csv(table, T / f"first_cash_{label}.csv.gz")


if __name__ == "__main__":
    main()
