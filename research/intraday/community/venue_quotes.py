"""Same time, signal and units on three trading books. No overlap-based portfolio."""

from __future__ import annotations

import numpy as np
import pandas as pd

from bars import single
from comparison import archived, decode, walk, minimum, STEP
from depth_history import days
from quotes import epoch_ms
from venue_data import VENUES, COINS, JAN
from venues import root, stamp, stamp_file, avg
from market import csv
from public_data import T
from recipes import SOURCE_DATES

DEPTH = (1.0, 0.5)
UNION = "UNION"


def past_sizes(c, grid):
    # Use a common prior trade bar, so no venue may choose an easier quantity
    # after seeing the book. Never resize an exit using the new market price.
    tags = ["2025-12"] + [d.strftime("%Y-%m") for d in days()]
    px = np.concatenate([single("m1", c + "USDT", t)[0][:, 3] for t in tags])
    minute = (grid - epoch_ms(JAN)) // 60000 + 31 * 1440
    known = px[minute - 1]
    units = np.floor(250.0 / known / STEP) * STEP
    units[~np.isfinite(known) | ~(known > 0)] = 0.0
    assert ((units * known <= 250.0 + 1e-8) | (units == 0)).all()
    return units


def funded(r, start, stop):
    t = r.sec.to_numpy()
    amount = np.r_[0.0, (r.rate * r.px).cumsum().to_numpy()]
    return (
        amount[t.searchsorted(stop, "right")] - amount[t.searchsorted(start, "right")]
    )


def use(book, qty, active, side, depth, age):
    return walk({**book, "quantity": qty, "enough": active}, side, depth, age)


def execution(book, grid, qty, rates, length, side, depth, age):
    """Align the *same* lots to the two legs. Day boundary is a separate miss."""
    mid = book["mid"]
    ok = (qty > 0) & (qty * mid >= minimum(book["info"]["symbol"], grid) - 1e-8)
    a = use(book, qty, ok, side, depth, age)
    b = use(book, np.roll(qty, length), np.roll(qty > 0, length), -side, depth, age)
    i = np.arange(len(grid))
    j = np.minimum(i + length, len(i) - 1)
    same = grid[j] - grid == length * 60000
    same &= grid // 86400000 == grid[j] // 86400000
    start = (grid - epoch_ms(JAN)) // 1000
    funding = funded(rates, start, start + 60 * length)
    entry, exit_ = a["price"], b["price"][j]
    matched = same & a["match"] & b["match"][j]
    gross = side * (exit_ - entry) / entry * 1e4
    commission = a["fee"] * (1 + exit_ / entry)
    flow = -side * funding / entry * 1e4
    net = gross + flow - commission
    friction = commission + side * (entry - mid + mid[j] - exit_) / entry * 1e4
    assert (friction[matched] >= -1e-7).all()
    assert np.isfinite(net[matched]).all()
    valid = book["valid"]
    expired = valid & (book["age"] > 1e3 * age)
    return dict(
        same=same,
        missing=~valid,
        stale=expired,
        under=(~ok) & valid,
        accepted=a["admitted"],
        entered=a["match"],
        exit_miss=same & a["match"] & ~b["match"][j],
        exit_stale=same & a["match"] & expired[j],
        exit_bad=same & a["match"] & (~valid[j]),
        exit_thin=same & a["match"] & b["admitted"][j] & (~b["match"][j]),
        matched=matched,
        gross=gross,
        net=net,
        fees=commission,
        funding=flow,
        friction=friction,
    )


def signals(c, grid):
    folder = root(c, "USDT")
    assert stamp_file(folder).read_text() == stamp()
    minute = (grid - epoch_ms(JAN)) // 60_000
    look = {}
    with np.load(folder / "common.npz") as f:
        assert set(f.files) == set(SOURCE_DATES)
        for k in SOURCE_DATES:
            mask = np.zeros(2 * len(minute), bool)
            data = f[k]
            loc = np.searchsorted(minute, data[:, 0])
            ok = (loc < len(minute)) & (
                minute[np.minimum(len(minute) - 1, loc)] == data[:, 0]
            )
            index = loc[ok] + (data[ok, 1] < 0) * len(minute)
            mask[index] = True
            assert len(index) == int(mask.sum())
            look[k] = mask
    look[UNION] = np.logical_or.reduce(list(look.values()))
    return look


def detail(c, books, grid, qty, ra, sel, length, depth, age):
    outcome = {}
    for v, a in books.items():
        sides = [
            execution(a, grid, qty, ra[v], length, side, depth, age) for side in (1, -1)
        ]
        outcome[v] = {k: np.concatenate([z[k] for z in sides]) for k in sides[0]}
    shared = np.logical_and.reduce([k["matched"] for k in outcome.values()])
    date_index = np.tile(grid // 86400000, 2)
    for rule, x in sel.items():
        use = x & shared
        days = np.unique(date_index[use])
        for v, r in outcome.items():
            closed = x & r["matched"]
            gap = r["net"] - outcome["USDT"]["net"]

            def count(key):
                return int((r[key] & x).sum())

            assert count("exit_miss") == sum(
                count(k) for k in ("exit_bad", "exit_stale", "exit_thin")
            )
            yield dict(
                asset=c,
                venue=v,
                rule=rule,
                minutes=length,
                depth=depth,
                max_age=age,
                signals=int(x.sum()),
                cross_day=int((x & ~r["same"]).sum()),
                **{
                    k: count(k)
                    for k in (
                        "missing",
                        "stale",
                        "under",
                        "accepted",
                        "entered",
                        "exit_miss",
                        "exit_bad",
                        "exit_stale",
                        "exit_thin",
                        "matched",
                    )
                },
                common=int(use.sum()),
                dates=len(days),
                gross_bp=avg(r["gross"][use]),
                funding_bp=avg(r["funding"][use]),
                fees_bp=avg(r["fees"][use]),
                friction_bp=avg(r["friction"][use]),
                net_bp=avg(r["net"][use]),
                delta_bp=avg(gap[use]),
                own_net_bp=avg(r["net"][closed]),
                better_days=sum(avg(gap[use & (date_index == d)]) > 0 for d in days),
            )


def run():
    frame, g, _ = archived("local", days())
    result = []
    for c in COINS:
        qty = past_sizes(c, g)
        sel = signals(c, g)
        books = {}
        rates = {}
        for v in VENUES:
            s = c + ("F0:USTF0" if v == "Bitfinex" else v)
            books[v] = decode(frame, g, s, "local", 250.0)
            suffix = (c + ("bf" if v == "Bitfinex" else v)).lower()
            rates[v] = pd.read_csv(T / f"venue_{suffix}_funding.csv.gz")
        for minutes in (15, 60, 240):
            for depth in DEPTH:
                for age in (5, 1):
                    result.extend(
                        detail(c, books, g, qty, rates, sel, minutes, depth, age)
                    )
    df = pd.DataFrame(result)
    assert len(df) == 2 * 3 * 2 * 2 * 3 * 22
    csv(df, T / "venue_depth_signals.csv.gz")


if __name__ == "__main__":
    run()
