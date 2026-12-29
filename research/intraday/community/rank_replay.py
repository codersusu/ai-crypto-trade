"""Report and reconcile rank-basis accounts on the common opportunity set."""

from __future__ import annotations

import argparse
import time
import numpy as np
import pandas as pd

from first_cash import SCENES, FLASH, bounds
from legacy import new_floors
from market import csv
from public_data import T, CACHE
from rank_data import Account, candidates, DELAYS, HOLD, SEC, targets, read
from rank_days import PERIODS
from rank_execution import ALLOCATION, FEEDS, START, book, schedule, tape


def envelope(a, x, balance, start, end):
    """Stress full inventory throughout each touched five-minute mark bar."""
    first = x.entry.to_numpy() // 300
    last = x.done.to_numpy() // 300
    n = last - first + 1
    idx = np.repeat(np.arange(len(x)), n)
    block = np.arange(len(idx)) + np.repeat(first - n.cumsum() + n, n)
    row = x.row.to_numpy()[idx] + block // 288 - x.day.to_numpy()[idx]
    assert np.array_equal(block // 288, a.info[row, 0])
    assert np.array_equal(a.info[x.row.to_numpy()[idx], 1], a.info[row, 1])
    v = a.mark[row, block % 288]
    valid = np.all(v > 0, axis=1) & (v[:, 1] >= v[:, 2])
    if not valid.all():
        raise ValueError(
            ("missing mark", x.iloc[np.unique(idx[~valid])].event.tolist())
        )
    lower, upper, exposure = bounds(
        x.receipts.to_numpy(),
        start,
        end,
        x.opening.to_numpy(),
        x.commission.to_numpy(),
        (x.qty * x.side).to_numpy(),
        x.pnl.to_numpy(),
        np.ones(len(x), bool),
        block,
        idx,
        v,
        x.charges.to_numpy(),
    )
    closed = np.bincount(last - start * 288, weights=x.pnl, minlength=len(lower))
    prior = START + np.r_[0.0, closed.cumsum()[:-1]]
    low, high = prior + lower, prior + upper
    assert (low > 0).all() and (low <= high).all()
    assert (low[287::288] <= balance + 1e-6).all() and (
        high[287::288] >= balance - 1e-6
    ).all()
    draw = 1 - low / np.maximum.accumulate(high)
    ratio = exposure / low
    n_days = end - start
    daily = pd.DataFrame(
        dict(
            day=np.arange(start, end),
            nav=balance,
            change=np.diff(balance, prepend=START),
            entries=np.bincount(x.day.to_numpy() - start, minlength=n_days),
            realized=closed.reshape(-1, 288).sum(1),
            low=low.reshape(-1, 288).min(1),
            high=high.reshape(-1, 288).max(1),
            stress=draw.reshape(-1, 288).max(1),
            exposure=exposure.reshape(-1, 288).max(1),
            ratio=ratio.reshape(-1, 288).max(1),
        )
    )
    return daily


def evaluate(a, events, feed, lag, period, start, end, scene, *, allocation=ALLOCATION):
    x, balance, status, peak = book(a, events, start, end, scene, allocation=allocation)
    assert len(x)
    days = envelope(a, x, balance, start, end)
    net = balance[-1] - START
    turnover = (x.qty * (x.opening + x.closing)).sum()
    assert np.allclose(x.pnl, x.gross - x.impact + x.funding - x.fees)
    assert np.allclose(x.prior_nav, np.r_[START, balance[:-1]][x.day - start])
    assert ((x.done // SEC < end) & (x.entry // SEC >= start)).all()
    retry = x.done - x.entry - HOLD
    meta = dict(feed=feed, lag=lag, period=period, scenario=scene)
    out = dict(
        **meta,
        signals=sum(status.values()),
        **status,
        days=len(days),
        active_days=(days.entries > 0).sum(),
        profitable=(x.pnl > 0).sum(),
        partial=(x.units < x.requested).sum(),
        retries=(retry > 0).sum(),
        p95_extra=retry.quantile(0.95),
        max_extra=retry.max(),
        unresolved=(x.residual > 0).sum(),
        residue_value=(x.residual * x.step * x.px).sum(),
        unresolved_pnl=x.loc[x.residual > 0, "pnl"].sum(),
        peak_slots=peak,
        settled=x.settlements.sum(),
        proxies=x.proxies.sum(),
        gross=x.gross.sum(),
        charges=x.charges.sum(),
        receipts=x.receipts.sum(),
        funding=x.funding.sum(),
        fees=x.fees.sum(),
        impact=x.impact.sum(),
        turnover=turnover,
        net_per_side=net * 1e4 / turnover,
        break_even_fee=(net + x.fees.sum()) * 1e4 / turnover,
        pnl=net,
        final=balance[-1],
        no_funding_fixed=net - x.funding.sum(),
        stress=days.stress.max(),
        peak_gross=days.exposure.max(),
        peak_ratio=days.ratio.max(),
        worst=days.change.min(),
        best=days.change.max(),
        outside_best_day=net - days.change.max(),
        outside_top5=net - x.pnl.nlargest(5).sum(),
        outside_top5_days=net - days.change.nlargest(5).sum(),
        shock=days.change.iloc[FLASH - start] if start <= FLASH < end else np.nan,
        cagr=(balance[-1] / START) ** (365 / len(days)) - 1,
    )
    return out, x.assign(**meta), days.assign(**meta)


def coverage(x):
    """All requested seconds, even if an earlier order would occupy the slot."""
    records = []
    for s, d, idx in targets(x):
        a, sa = read(s, d, idx)
        r, sr = read(s, d, idx, raw=True)
        assert sa == sr == "ok"
        b = r[:, 0]
        matched = (a[:, 0] > 0) & (b[:, 0] > 0)
        diff = 1e4 * np.abs(a[matched, 0] / b[matched, 0] - 1)
        records.append(
            dict(
                symbol=s,
                day=d,
                seconds=len(idx),
                both=matched.sum(),
                aggregate_only=((a[:, 0] > 0) & ~matched).sum(),
                raw_only=((b[:, 0] > 0) & ~matched).sum(),
                neither=((a[:, 0] <= 0) & (b[:, 0] <= 0)).sum(),
                different=(diff > 1e-7).sum(),
                above_1bp=(diff > 1).sum(),
                sum_abs=diff.sum(),
                max_abs=diff.max(initial=0.0),
                aggregate_volume=a[:, 3].sum(),
                raw_volume=b[:, 3].sum(),
                abs_volume=np.abs(a[:, 3] - b[:, 3]).sum(),
            )
        )
    return pd.DataFrame(records)


def overlap(x):
    pairs = [("aggregate", "raw"), ("raw", "aggressor")]
    out = []
    for (period, lag), g in x.groupby(["period", "lag"]):
        for base, alt in pairs:
            a = g[g.feed == base].set_index("event")
            b = g[g.feed == alt].set_index("event")
            joined = a.join(b, how="inner", rsuffix="_b")
            assert (joined.side == joined.side_b).all() and (
                joined.entry == joined.entry_b
            ).all()
            change = 1e4 * (joined.px_b / joined.px - 1) * joined.side
            exits = 1e4 * (joined.out_b / joined.out - 1) * joined.side
            out.append(
                dict(
                    period=period,
                    lag=lag,
                    baseline=base,
                    other=alt,
                    same=len(joined),
                    left=len(a) - len(joined),
                    right=len(b) - len(joined),
                    different_px=(change.abs() > 1e-7).sum(),
                    entry_bp=change.mean(),
                    entry_abs_bp=change.abs().mean(),
                    exit_bp=exits.mean(),
                    exit_abs_bp=exits.abs().mean(),
                    qty_changes=(joined.units != joined.units_b).sum(),
                    entry_turnover_a=(joined.qty * joined.px).sum(),
                    entry_turnover_b=(joined.qty_b * joined.px_b).sum(),
                    common_a=joined.pnl.sum(),
                    common_b=joined.pnl_b.sum(),
                    extra_a=a.pnl.sum() - joined.pnl.sum(),
                    extra_b=b.pnl.sum() - joined.pnl_b.sum(),
                )
            )
    return pd.DataFrame(out)


def full(a, x, selected, smoke):
    frames, orders, daily, unresolved = [], [], [], []
    raw = None
    grid = {}
    clock = time.monotonic()
    for feed in selected:
        use_raw = feed != "aggregate"
        if raw != use_raw:
            if raw is not None:
                grid.clear()
            grid = tape(x, raw=use_raw)
            raw = use_raw
        for lag in (62,) if smoke else DELAYS:
            events = schedule(a, x, grid, feed, lag)
            for period, (start, end) in PERIODS.items():
                if smoke and period != "whole":
                    continue
                for scene in SCENES:
                    summary, deals, days = evaluate(
                        a, events, feed, lag, period, start, end, scene
                    )
                    frames.append(summary)
                    if scene == "net":
                        orders.append(deals)
                        daily.append(days)
                    unresolved.append(deals[deals.residual > 0])
            print(feed, lag, "seconds", round(time.monotonic() - clock, 1), flush=True)
    return dict(
        performance=pd.DataFrame(frames),
        orders=pd.concat(orders),
        daily=pd.concat(daily),
        unresolved=pd.concat(unresolved),
    )


def main(feeds=None, pilot=None):
    a = Account()
    a.rules[:, 1] = new_floors(a.z)
    assert a.direct is not None
    x = candidates(a)
    if pilot:
        x = x[x.symbol < pilot]
    result = full(a, x, feeds or FEEDS, bool(pilot))
    if not feeds and not pilot:
        result["matches"] = overlap(result["orders"])
        result["seconds"] = coverage(x)
        root = T
    else:
        root = CACHE / "preview"
        root.mkdir(exist_ok=True)
    for k, table in result.items():
        csv(table, root / f"rank_second_{k}.csv.gz")
    print(
        result["performance"]
        .query("scenario=='net' and period=='whole'")[
            [
                "feed",
                "lag",
                "entered",
                "unresolved",
                "final",
                "stress",
                "peak_ratio",
                "funding",
                "outside_top5",
            ]
        ]
        .to_string(index=False)
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--feed", action="append", choices=FEEDS)
    cli.add_argument(
        "--pilot", help="Private pipeline test with complete symbols before this key"
    )
    opt = cli.parse_args()
    main(opt.feed, opt.pilot)
