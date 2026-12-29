"""Blackouts, source discrepancies, executable BBOs and unmatched trades."""

from __future__ import annotations

import argparse
import numpy as np
import pandas as pd

from rank_data import Account, candidates, DELAYS, SEC
from rank_days import PERIODS, CAL, new_floors
from rank_execution import FEEDS, tape, schedule
from rank_replay import evaluate
from rank_quotes import grid, period, OPEN, STOP
from first_cash import FLASH
from market import csv
from public_data import T, SRC, CACHE
from quotes import epoch_ms, D0

DEBATED = [
    CAL.get_loc(j) for j in ("2024-10-28", "2025-01-14", "2025-10-10", "2022-05-12")
]
MASKS = {
    "shock": {FLASH, FLASH + 1},
    "disputed": {i + dt for i in DEBATED for dt in (0, 1)},
}
QTY = {"half": 0.5, "full": 1.0}


def convert(e, share):
    """Bid for a sell, ask for a buy. Unlike the trades feed, quantity is displayed lots."""
    k, j = (4, 2) if e.side > 0 else (2, 4)
    px = e.tick[k]
    tick = np.array([px, px, px, share * e.tick[k + 1]])
    out = e.retry[:, j]
    retry = np.column_stack([out, out, out, share * e.retry[:, j + 1]])
    return e._replace(tick=tick, retry=retry, displayed=True)


def event_rows(events, lag):
    for e in events:
        q = e.tick
        valid = q[0] > 0
        bid, ask = q[2], q[4]
        k = 4 if e.side == 1 else 2
        qtime = epoch_ms(D0) + e.entry * 1000
        yield dict(
            event=e.event,
            symbol=e.symbol,
            rank=e.rank,
            lag=lag,
            day=e.day,
            side=e.side,
            quoted=valid,
            age_ms=qtime - q[0] / 1000 if valid else np.nan,
            postdated=bool(valid and q[1] / 1000 > qtime),
            spread=2e4 * (ask - bid) / (ask + bid) if valid else np.nan,
            amount=q[k] * q[k + 1],
            price=q[k],
            exit_at_due=e.retry[0, 0] > 0,
        )


def obstruction(z, days, dates):
    """Attribute original inventory, never discard an exit because it crosses a date."""
    inside = z.day.isin(dates)
    touched = z[z.day.isin(dates) | (z.done // SEC).isin(dates)]
    return dict(
        touched=len(touched),
        on_date=inside.sum(),
        touched_pnl=touched.pnl.sum(),
        new_pnl=z.loc[inside, "pnl"].sum(),
        change=days.loc[days.day.isin(dates), "change"].sum(),
        flash_affected=((z.day <= FLASH) & (z.done // SEC >= FLASH)).sum(),
        flash_change=days.loc[days.day.eq(FLASH), "change"].sum(),
    )


def compare(x, feed, lag, main, alt, label):
    left = main.set_index("event")
    right = alt.set_index("event")
    z = left.join(right, rsuffix="_b", how="inner")
    assert (z.entry == z.entry_b).all() and (z.side == z.side_b).all()
    e = (z.px_b / z.px - 1) * z.side * 10000
    f = (z.out / z.out_b - 1) * z.side * 10000

    # Positive means more expensive on the trade feed than at the touch.
    def shortfall(a, b):
        return (b - a) * z.side

    amt = (shortfall(z.px, z.px_b) - shortfall(z.out, z.out_b)) * np.minimum(
        z.qty, z.qty_b
    )
    return dict(
        quote=label,
        feed=feed,
        lag=lag,
        signals=len(x),
        both=len(z),
        only_quotes=len(left) - len(z),
        only_trades=len(right) - len(z),
        entry_worse=e.mean(),
        exit_worse=f.mean(),
        difference_min_qty=amt.sum(),
        common_quotes=z.pnl.sum(),
        common_trades=z.pnl_b.sum(),
        extra_quotes=left.pnl.sum() - z.pnl.sum(),
        extra_trades=right.pnl.sum() - z.pnl_b.sum(),
    )


def quote_accounts(a, x):
    selection = period(x)
    bbo = grid(selection)
    watch, summaries, orders = [], [], []
    for lag in DELAYS:
        quoted = schedule(a, selection, bbo, "aggregate", lag)
        watch.extend(event_rows(quoted, lag))
        for label, share in QTY.items():
            events = [convert(e, share) for e in quoted]
            for scene in ("quote", "fee_only", "net"):
                summary, z, _ = evaluate(
                    a, events, label, lag, "book", OPEN, STOP, scene
                )
                summaries.append(summary)
                orders.append(z)
    return summaries, orders, pd.DataFrame(watch)


def effects(a, x):
    main = pd.read_csv(T / "rank_second_orders.csv.gz")
    paths = pd.read_csv(T / "rank_second_daily.csv.gz")
    summaries, orders, watch = quote_accounts(a, x)
    checks = []
    for feed in FEEDS:
        seconds = tape(x, feed != "aggregate")
        for lag in DELAYS:
            events = schedule(a, x, seconds, feed, lag)
            frame, z, _ = evaluate(a, events, feed, lag, "book", OPEN, STOP, "net")
            summaries.append(frame)
            orders.append(z)
            for name in QTY:
                q = next(
                    m
                    for m in orders
                    if m.feed.iat[0] == name
                    and m.lag.iat[0] == lag
                    and m.scenario.iat[0] == "quote"
                )
                checks.append(compare(period(x), feed, lag, q, z, name))
            for part in ("whole", "late"):
                p, q = PERIODS[part]
                dates = paths[
                    (paths.feed == feed) & (paths.lag == lag) & (paths.period == part)
                ]
                taken = main[
                    (main.feed == feed) & (main.lag == lag) & (main.period == part)
                ]
                assert len(dates) == q - p
                for reason, skip in MASKS.items():
                    keep = [e for e in events if e.day not in skip]
                    report, _, _ = evaluate(a, keep, feed, lag, part, p, q, "net")
                    report.update(
                        mask=reason,
                        baseline=taken.pnl.sum(),
                        **obstruction(taken, dates, skip),
                    )
                    summaries.append(report)
        del seconds
        print("checked", feed, flush=True)
    return dict(
        checks=pd.DataFrame(summaries),
        book_orders=pd.concat(orders),
        book_signals=watch,
        book_matches=pd.DataFrame(checks),
    )


def conflicts():
    """Each relevant contract-day is keyed by the historical symbol, including relistings."""
    records = []
    for name in ("rank_seconds", "rank_prints"):
        x = pd.read_csv(SRC / f"{name}.csv.gz", keep_default_na=False)
        x["day"] = (pd.to_datetime(x.date) - pd.Timestamp(D0)).dt.days
        x["coverage"] = x.volume_matched / x.basis
        x["abs_ratio"] = x.abs_usd / x.basis
        records.append(
            x.set_index(["identity", "day"])[
                ["rows", "gaps", "mismatch", "checked", "coverage", "abs_ratio"]
            ]
        )
    flags = records[0].join(records[1], how="outer", lsuffix="_agg", rsuffix="_raw")
    assert len(flags) == 617
    selected = pd.read_csv(T / "rank_second_orders.csv.gz")
    z = selected[selected.period == "whole"].copy()
    output = []
    for leg, s in (("open", z.entry), ("exit", z.done)):
        keys = pd.MultiIndex.from_arrays([z.symbol, s // SEC], names=flags.index.names)
        idx = flags.reindex(keys)
        assert idx.rows_raw.notna().all()
        m = z[["feed", "lag", "event", "symbol", "side", "rank", "pnl"]].copy()
        m["day"] = s // SEC
        m["leg"] = leg
        m["notional"] = z.qty * (z.px if leg == "open" else z.out)
        m["raw_diff"] = idx.abs_ratio_raw.to_numpy()
        m["agg_diff"] = idx.abs_ratio_agg.to_numpy()
        m["raw_weight"] = idx.coverage_raw.to_numpy()
        output.append(m)
    return flags.reset_index(), pd.concat(output)


def main(check_quotes):
    a = Account()
    a.rules[:, 1] = new_floors(a.z)
    x = candidates(a)
    if check_quotes:
        stats, _, times = quote_accounts(a, x)
        csv(pd.DataFrame(stats), CACHE / "preview/rank_bbo.csv")
        print(times.groupby("lag").quoted.agg(["sum", "count"]))
        return
    results = effects(a, x)
    results["conflicts"], results["legs"] = conflicts()
    for name, z in results.items():
        csv(z, T / f"rank_{name}.csv.gz")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check-quotes", action="store_true")
    main(cli.parse_args().check_quotes)
