"""Static short-squeeze stress on the published second-by-second portfolios.

No stress path places new orders or attempts to estimate a liquidation probability.
Use the full inventory in every touched mark candle. This can double-count
non-contemporaneous positions in a five-minute interval.
"""

import numpy as np
import pandas as pd

from rank_days import Account, PERIODS
from public_data import T
from market import csv

LINE = 0.05
LABELS = ("normal", "two", "all", "one")
LEVEL = (0.0, 5.0, 2.0, 11.31)
KEYS = ["feed", "lag", "period"]


def concentration(block, sym, short, size):
    """Sum repeated contract exposure first, then find two largest different symbols."""
    idx = np.flatnonzero(short > 0)
    if not len(idx):
        return (
            np.zeros(size),
            np.zeros(size),
            np.zeros(size),
            np.full(size, -1),
            np.zeros(size, dtype=bool),
        )
    order = idx[np.lexsort((sym[idx], block[idx]))]
    x, y = block[order], sym[order]
    start = np.flatnonzero(np.r_[True, (x[1:] != x[:-1]) | (y[1:] != y[:-1])])
    totals = np.add.reduceat(short[order], start)
    b, s = x[start], y[start]
    order2 = np.lexsort((s, -totals, b))
    b, s, z = b[order2], s[order2], totals[order2]
    first = np.flatnonzero(np.r_[True, b[1:] != b[:-1]])
    next_slot = first[np.diff(np.r_[first, len(b)]) > 1] + 1
    top = np.zeros(size)
    top2 = np.zeros(size)
    names = np.full(size, -1)
    names[b[first]] = s[first]
    top[b[first]] = z[first]
    top2[b[next_slot]] = z[next_slot]
    all_short = np.bincount(b, weights=z, minlength=size)
    same = (
        np.bincount(
            x[start], weights=(np.diff(np.r_[start, len(x)]) > 1), minlength=size
        )
        > 0
    )
    assert (top >= top2).all() and (top + top2 <= all_short + 1e-8).all()
    return top, top2, all_short, names, same


def levels(low, exposure, top, two, short):
    head = low - LINE * exposure
    gap = np.divide(
        head, (1 + LINE) * top, out=np.full(len(low), np.inf), where=top > 0
    )
    quantities = (np.zeros(len(top)), top + two, short, top)
    return (
        head,
        gap,
        {
            k: head - (1 + LINE) * jump * x
            for k, jump, x in zip(LABELS, LEVEL, quantities)
        },
    )


def simulate(a, deals, days, first, end, meta):
    n = (end - first) * 288
    base = first * 288
    start = deals.entry.to_numpy() // 300 - base
    finish = deals.done.to_numpy() // 300 - base
    length = finish - start + 1
    trades = np.repeat(np.arange(len(deals)), length)
    blocks = np.arange(len(trades)) + np.repeat(
        start - length.cumsum() + length, length
    )
    assert (blocks >= 0).all() and (blocks < n).all()
    slots = (
        deals.row.to_numpy()[trades]
        + blocks // 288
        + first
        - deals.day.to_numpy()[trades]
    )
    mark = a.mark[slots, blocks % 288]
    assert (mark > 0).all() and np.array_equal(a.info[slots, 0], blocks // 288 + first)
    assert np.array_equal(a.info[slots, 1], a.info[deals.row.to_numpy()[trades], 1])
    qty = (deals.qty * deals.side).to_numpy()[trades]
    basis = deals.opening.to_numpy()[trades]
    costs = (deals.commission - deals.charges).to_numpy()[trades]
    pnl = deals.pnl.to_numpy()
    adverse = np.where(qty > 0, mark[:, 2], mark[:, 1])
    loss = np.minimum(np.minimum((adverse - basis) * qty - costs, 0.0), pnl[trades])
    closed = np.bincount(finish, weights=pnl, minlength=n)
    prior = 1000 + np.r_[0.0, closed.cumsum()[:-1]]
    low = prior + np.bincount(blocks, weights=loss, minlength=n)
    gross = np.abs(qty) * mark[:, 1]
    exposure = np.bincount(blocks, weights=gross, minlength=n)
    short = np.where(qty < 0, gross, 0.0)
    b_top, b_two, b_short, ids, same = concentration(blocks, a.info[slots, 1], short, n)
    # Verify both sides of the daily envelope independently of the submitter.
    profit = (deals.receipts - deals.commission).to_numpy()[trades]
    gain = np.maximum(
        np.maximum(
            (np.where(qty > 0, mark[:, 1], mark[:, 2]) - basis) * qty + profit, 0.0
        ),
        pnl[trades],
    )
    high = prior + np.bincount(blocks, weights=gain, minlength=n)
    draw = 1 - low / np.maximum.accumulate(high)
    for name, array, fn in [
        ("low", low, np.min),
        ("high", high, np.max),
        ("exposure", exposure, np.max),
        ("ratio", exposure / low, np.max),
        ("stress", draw, np.max),
    ]:
        np.testing.assert_allclose(
            fn(array.reshape(-1, 288), axis=1), days[name], rtol=1e-8, atol=2e-6
        )
    head, gap, cases = levels(low, exposure, b_top, b_two, b_short)
    prev = np.repeat(np.r_[1000, days.nav.to_numpy()[:-1]], 288)
    index = int(np.argmin(gap))
    assert np.isfinite(gap[index])
    owner = ids[index]
    candidates = slots[(blocks == index) & (a.info[slots, 1] == owner) & (qty < 0)]
    assert len(candidates) and (candidates == candidates[0]).all()
    mark_id = candidates[0]
    h = a.mark[mark_id, index % 288]
    row = dict(
        **meta,
        days=end - first,
        short_blocks=(b_short > 0).sum(),
        merged=same.sum(),
        peak=draw.max(),
        equity=low[index],
        exposure=exposure[index],
        margin=head[index],
        largest=b_top[index],
        total_short=b_short[index],
        shock=gap[index],
        block=base + index,
        day=first + index // 288,
        identity=a.z.symbol.iloc[mark_id],
        bar_low=h[2],
        bar_high=h[1],
        overlap=int(same[index]),
    )
    table = pd.DataFrame(dict(day=np.arange(first, end), **meta))
    table["has_short"] = (b_short.reshape(-1, 288) > 0).sum(1)
    table["merged"] = same.reshape(-1, 288).sum(1)
    g = gap.reshape(-1, 288).min(1)
    table["shock"] = np.where(np.isfinite(g), g, np.nan)
    for name, margin in cases.items():
        worst = (margin / prev).reshape(-1, 288).min(1)
        table[name] = worst
        row[name + "_min"] = worst.min()
        row[name + "_days"] = (worst <= 0).sum()
    return row, table


def main():
    a = Account()
    summaries = []
    daily = []
    for f, label in [(5, "rank_second"), (25, "rank_budget")]:

        def read(k):
            frame = pd.read_csv(T / f"{label}_{k}.csv.gz")
            return frame[frame.period.isin(["whole", "late"])].groupby(KEYS)

        nav = read("daily")
        for key, positions in read("orders"):
            first, end = PERIODS[key[-1]]
            info = dict(zip(KEYS, key)) | dict(fraction=f)
            summary, table = simulate(
                a, positions, nav.get_group(key), first, end, info
            )
            summaries.append(summary)
            daily.append(table)
        print(f, len(summaries), flush=True)
    data = pd.DataFrame(summaries)
    assert len(data) == 60
    csv(data, T / "rank_margin.csv")
    csv(pd.concat(daily), T / "rank_margin_days.csv.gz")
    print(
        data.query("feed=='aggregate' and lag==62").to_string(index=False), flush=True
    )


if __name__ == "__main__":
    main()
