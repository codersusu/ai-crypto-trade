"""Disjoint quote-sample diagnostics for selection on exit depth.

Independent tickets overlap, use an approximate queue and never form an account.
Only processed summaries are released. No per-quote proprietary feed is included.
"""

import argparse
import numpy as np
import pandas as pd
from panel import CAL, calendar, panel, VOLUME, VWAP, OPEN, CLOSE
from replay import signal, resolve_rules
from signals import HORIZONS
from more_quotes import OLD, MORE, portion
from bbo_check import at_pair, overview
from evaluate import write_csv
from inference import bounds, SEED, REPS
from archive import CACHE, TABLE


def units(x, step):
    return int(np.floor(x / step + 1e-10)) if x > 0 and step > 0 else 0


def passive_exit(tape, mark, fund, row, side, entry, step, quantity, i, h):
    """Integer units outstanding; full adverse or VWAP exits, same partial quantities."""
    j = i + h
    assert j > i and i % 15 == 2
    left = quantity
    adverse = ideal = funding = 0.0
    last = entry
    for u in range(i + 1, 2880):
        k = row + u // 1440
        v = u % 1440
        if v % 60 == 0:
            fr = fund[k, v // 60, 0]
            if np.isfinite(fr):
                p = mark[k, v // 5, 0]
                funding -= side * step * left * fr * (p if p > 0 else last)
        if tape[k, v, CLOSE] > 0:
            last = tape[k, v, CLOSE]
        if u < j:
            continue
        prev = tape[row + (u - 1) // 1440, (u - 1) % 1440]
        bar = tape[k, v]
        if not (bar[VWAP] > 0 and prev[CLOSE] > 0):
            continue
        cap = min(units(bar[VOLUME] * 0.001, step), units(prev[VOLUME] * 0.001, step))
        done = min(left, cap)
        if not done:
            continue
        adverse += done * step * side * min(side * bar[OPEN], side * bar[VWAP])
        ideal += done * step * bar[VWAP]
        left -= done
        if not left:
            break
    gross = step * quantity * entry
    end_value = step * left * last
    loss = end_value * (1 if side == 1 else 5)
    net = (
        side * (adverse + end_value - gross)
        + funding
        - 0.0002 * gross
        - 0.0012 * adverse
        - loss
    )
    best = (
        side * (ideal + end_value - gross)
        + funding
        - 0.0002 * gross
        - 0.0005 * ideal
        - loss
    )
    return dict(
        entry=gross,
        price=side * (adverse + end_value - gross),
        funding=funding,
        fee=0.0002 * gross + 0.0012 * adverse,
        retry=u - j,
        lost=loss,
        net=net,
        ideal=best,
    )


def decision(info, book, dec, side, i, grid, minimum, prev, now):
    if not info:
        return "missing_book", 0, 0, np.nan
    if not book.valid:
        return "invalid", 0, 0, np.nan
    if book.reject:
        return "post_reject", 0, 0, np.nan
    target = dec[1 if side == 1 else 3]
    if not (grid > 0 and target > 0 and prev[CLOSE] > 0 and prev[VOLUME] > 0):
        return "missing", 0, 0, target
    want = min(units(50 / target, grid), units(0.001 * prev[VOLUME], grid))
    if grid * want * target + 1e-8 < minimum:
        return "minimum", want, 0, target
    got = min(want, units(0.001 * now[VOLUME], grid))
    if not got:
        return "no_capacity", want, 0, target
    if not book.queue:
        return "queue_miss", want, 0, target
    return "fill", want, got, target


def run(names, added):
    z, r = calendar()
    tape = panel("minute")
    mark = panel("mark")
    fund = panel("fund")
    rules = resolve_rules()
    sigs = {n: signal(n) for n in names}
    folder = MORE if added else OLD
    audit = pd.read_csv(TABLE / "book_extension.csv") if added else None
    data = []
    joined = []
    for d, symbol, rank in portion(added):
        day = CAL.get_loc(d)
        row = r[day, rank - 1]
        assert z.pair.iloc[row] == symbol and z.id.iloc[row] == z.id.iloc[row + 1]
        grid, minimum, _ = rules[row]
        tag = f"{d:%Y-%m-%d}_{symbol}"
        good = (
            not added
            or audit.loc[
                (audit.day == str(d.date())) & (audit.symbol == symbol), "status"
            ].item()
            == "ok"
        )
        if good:
            book = pd.read_parquet(folder / f"{tag}.parquet").set_index(
                ["slot", "side"]
            )
            with np.load(folder / f"{tag}_snapshot.npz") as x:
                dec = x["snap"][0]
        choices = []
        for name, sig in sigs.items():
            h = HORIZONS[name]
            series = sig[day * 96 : day * 96 + 96, rank - 1]
            for t in np.flatnonzero(series):
                side = int(series[t])
                i = 15 * int(t) + 2
                choices.append((name, h, int(t), side))
                b = book.loc[(t, side)] if good else None
                status, want, qty, px = decision(
                    good,
                    b,
                    dec[t] if good else None,
                    side,
                    i,
                    grid,
                    minimum,
                    tape[row, i - 1],
                    tape[row, i],
                )
                info = dict(
                    rule=name,
                    day=d,
                    minute=i,
                    rank=rank,
                    status=status,
                    partial=bool(qty and qty < want),
                    strict=bool(qty and b.through),
                )
                if qty:
                    assert 0 < qty * px * grid <= 50 + 1e-8
                    profit = passive_exit(
                        tape, mark, fund, row, side, px, grid, qty, i, h
                    )
                else:
                    profit = dict(
                        entry=0.0,
                        price=0.0,
                        funding=0.0,
                        fee=0.0,
                        retry=0,
                        lost=0.0,
                        net=0.0,
                        ideal=0.0,
                    )
                data.append(dict(**info, **profit))
        if good and choices:
            joined.extend(
                at_pair(d, symbol, rank, row, choices, tape, fund, mark, folder=folder)
            )
    frame = pd.DataFrame(data)
    np.testing.assert_allclose(
        frame.price + frame.funding - frame.fee - frame.lost, frame.net, atol=1e-9
    )
    return frame, pd.DataFrame(joined)


def single_lot(opened, hold):
    # Post-hoc exposure diagnostic. A completed exit cannot free a slot in
    # the same minute. No new order on the same listing until it is flat.
    n = 0
    net = 0.0
    for _, v in opened.groupby(["day", "rank"]):
        next_open = -1
        for row in v.sort_values("minute").itertuples():
            if row.minute <= next_open:
                continue
            next_open = row.minute + hold + row.retry
            net += row.net
            n += 1
    return n, net


def summarize(frame, added, names):
    dates = sorted({d for d, s, r in portion(added)})
    sample = "additional" if added else "initial"
    rows = []
    days = []
    for proxy in ("queue", "through"):
        z = frame.copy()
        if proxy == "through":
            z.loc[
                ~z.strict,
                ["entry", "net", "ideal", "price", "fee", "funding", "lost", "retry"],
            ] = 0
        by_day = (
            z.groupby(["day", "rule"])
            .net.sum()
            .unstack()
            .reindex(index=dates, columns=names)
            .fillna(0.0)
        )
        x = by_day.values
        boot = x[
            np.random.default_rng(SEED).integers(len(dates), size=(REPS, len(dates)))
        ].mean(axis=1)
        ci = bounds(x.mean(0), boot)
        days.append(
            by_day.rename_axis("day")
            .reset_index()
            .assign(sample=sample, execution=proxy)
        )
        for j, n in enumerate(names):
            g = z[z.rule == n]
            pnl = by_day[n]
            opened = g[g.entry > 0]
            order = opened.entry.sum()
            active = opened.day.nunique()
            singles, dollars = single_lot(opened, HORIZONS[n])
            rows.append(
                dict(
                    rule=n,
                    sample=sample,
                    execution=proxy,
                    days=len(dates),
                    attempts=len(g),
                    event_days=g.day.nunique(),
                    filled_days=active,
                    no_overlap_count=singles,
                    no_overlap_net=dollars,
                    quote_missing=g.status.isin(["missing_book", "invalid"]).sum(),
                    post_reject=(g.status == "post_reject").sum(),
                    below_min=(g.status == "minimum").sum(),
                    capacity_zero=(g.status == "no_capacity").sum(),
                    queue_miss=(g.status == "queue_miss").sum(),
                    fills=len(opened),
                    partial=opened.partial.sum(),
                    retried=(opened.retry > 0).sum(),
                    retry_max=opened.retry.max(),
                    unresolved=(opened.lost > 0).sum(),
                    entry_usdt=order,
                    price=g.price.sum(),
                    fee=g.fee.sum(),
                    funding=g.funding.sum(),
                    exit_penalty=g.lost.sum(),
                    net_usdt=pnl.sum(),
                    ideal_net_usdt=g.ideal.sum(),
                    net_per_entry_bp=pnl.sum() / order * 1e4 if order else np.nan,
                    mean_day=pnl.mean(),
                    ex_top_usdt=pnl.sum() - pnl.max(),
                    worst_day=pnl.min(),
                    best_day=pnl.max(),
                    positive_days=(pnl > 0).sum(),
                    lower=ci["low"][j] if active > 1 else np.nan,
                    upper=ci["high"][j] if active > 1 else np.nan,
                    simultaneous_lower=ci["simultaneous_low"][j]
                    if active > 1
                    else np.nan,
                    simultaneous_upper=ci["simultaneous_high"][j]
                    if active > 1
                    else np.nan,
                )
            )
    return pd.DataFrame(rows), pd.concat(days, ignore_index=True)


def main(modes):
    sums = []
    dates = []
    for added in (False, True):
        tag = "added" if added else "original"
        for m in modes:
            oi = {"DROP", "BUILD", "OI_CTRL"}
            names = [k for k in HORIZONS if (k in oi) == (m == "oi")]
            frame, paired = run(names, added)
            frame.to_parquet(CACHE / f"passive_{tag}_{m}.parquet", index=False)
            paired.to_parquet(CACHE / f"inside_{tag}_{m}.parquet", index=False)
            print(tag, m, frame.status.value_counts().to_dict(), flush=True)
        if "oi" in modes:

            def combine(k):
                return pd.concat(
                    [
                        pd.read_parquet(CACHE / f"{k}_{tag}_{m}.parquet")
                        for m in ("main", "oi")
                    ],
                    ignore_index=True,
                )

            data, daily = summarize(combine("passive"), added, list(HORIZONS))
            sums.append(data)
            dates.append(daily)
            if added:
                control = overview(combine("inside"))
                for k, hold in HORIZONS.items():
                    if not control.rule.eq(k).any():
                        control.loc[
                            len(control), ["rule", "hold", "attempts", "days"]
                        ] = [k, hold, 0, 0]
                write_csv(control, "bbo_additional")
    if "oi" in modes:
        a = pd.concat(sums, ignore_index=True)
        write_csv(a, "passive")
        write_csv(pd.concat(dates, ignore_index=True), "passive_days")
        print(
            a.query("execution=='queue'")[
                [
                    "sample",
                    "rule",
                    "attempts",
                    "fills",
                    "net_usdt",
                    "ideal_net_usdt",
                    "ex_top_usdt",
                    "simultaneous_lower",
                ]
            ]
            .round(3)
            .to_string(index=False)
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("modes", nargs="+", choices=["main", "oi"])
    main(p.parse_args().modes)
