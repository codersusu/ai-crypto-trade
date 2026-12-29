"""Measure the actual difference between a missing print and a missing market.

No ex-post absence-of-trades indicator is used to place an order. The
subgroups describe the outcome of the diagnostic after submitting.
"""

from __future__ import annotations

import argparse
import gc
import numpy as np
import pandas as pd
from comparison import archived, decode
from depth_history import days
from execution import Case, STEP, replay
from ledger import verify
from market import csv
from public_data import CACHE, T, epoch_ms
from quotes import ROOT, sha
from recipes import SOURCE_DATES
from venue_data import FEES, VENUES, COINS, JAN, N, load, generate, venue_grid
from venue_quotes import execution, past_sizes
from venues import root, stamp, stamp_file, details

WORK = CACHE / "no_print"
RESULTS = ("priced", "comparison", "days")
FEES_TO_TEST = (0.0, 4.0, 5.0)


def signature():
    return (
        stamp()
        + " "
        + " ".join(
            sha(ROOT / f) for f in ("no_print.py", "venue_quotes.py", "comparison.py")
        )
    )


def reprice(c, v, m, a, books):
    path = root(c, v)
    assert stamp_file(path).read_text() == stamp()
    old = pd.read_parquet(path / "accounting.parquet")
    ref = old.loc[old.period.eq("year") & old.scenario.eq("standard")].set_index("rule")
    rows = []
    for rule in SOURCE_DATES:
        for commission in FEES_TO_TEST:
            cfg = Case(commission)
            d, r, f = replay(books[rule], m.seconds, a, cfg, 0, N)
            check = verify(d, r, f, cfg, a, m.seconds)
            if commission == FEES[v]:
                assert check["movement_hash"] == ref.loc[rule, "movement_hash"]
            info = details(d, r)
            assert info["trades"] == check.pop("trades")
            rows.append(
                dict(
                    asset=c,
                    venue=v,
                    rule=rule,
                    charge=commission,
                    original=commission == FEES[v],
                    **info,
                    **check,
                )
            )
    return pd.DataFrame(rows)


def fractions(seconds, y, idx):
    ticks = seconds[idx]
    prior = y[idx // 60]
    valid = (prior[:, 0] > 0) & (prior[:, 1] > 0)
    qty = np.floor(
        np.minimum(250.0, prior[:, 1] * 0.001)
        / np.where(valid, prior[:, 0] * STEP, 1.0)
    )
    enough = valid & (qty > 0) & (qty * STEP * prior[:, 0] + 1e-10 >= prior[:, 2])
    traded = ticks[:, 0] > 0
    cap = np.floor(
        0.01
        * ticks[:, 4].astype(float)
        / np.where(traded, ticks[:, 0] * 0.0001 * STEP, 1.0)
    )
    state = np.select(
        [~valid, ~enough, ~traded, cap < 1, cap < qty],
        ["no_prior", "below_min", "no_tick", "too_thin", "partial"],
        default="full",
    )
    return state, traded


def flags(data, second):
    n = len(second)
    at = second // 60
    selector = np.zeros(2 * n, dtype=bool)
    for k in SOURCE_DATES:
        x = data[k].tickets
        i = np.searchsorted(at, x[:, 0])
        ok = (i < n) & (at[np.minimum(i, n - 1)] == x[:, 0])
        selector[i[ok] + (x[ok, 1] < 0) * n] = True
    return selector


def bounds(values, cohort, w):
    n = np.bincount(cohort, minlength=w.shape[1])
    totals = np.bincount(cohort, weights=values, minlength=w.shape[1])
    b = w @ n
    if not n.sum():
        return np.nan, np.nan
    return np.quantile((w @ totals)[b > 0] / b[b > 0], [0.025, 0.975])


def mean(x):
    return float(np.mean(x)) if len(x) else np.nan


def measure(c, v, m, y, signals):
    intervals = days()
    counts = np.random.default_rng(20261229).multinomial(
        len(intervals), np.full(len(intervals), 1 / len(intervals)), size=5000
    )
    symbol = c + ("F0:USTF0" if v == "Bitfinex" else v)
    summary, parts = [], []
    for clock in ("server", "local"):
        frame, timestamps, bucket = archived(clock, intervals)
        qty = past_sizes(c, timestamps)
        t = (timestamps - epoch_ms(JAN)) // 1000
        assert np.all(t % 60 == 2)
        book = decode(frame, timestamps, symbol, clock, 250.0)
        union = flags(signals, t)
        state, trade = fractions(m.seconds, y, t)

        def both(z):
            return np.tile(z, 2)

        key = both(np.unique(bucket, return_inverse=True)[1])
        sets = dict(all=np.ones(len(union), bool), signals=union)
        cuts = dict(total=sets["all"], no_print=both(~trade), print=both(trade))
        cuts.update(
            {
                name: both(state == name)
                for name in (
                    "no_prior",
                    "below_min",
                    "no_tick",
                    "too_thin",
                    "partial",
                    "full",
                )
            }
        )
        assert (np.sum(list(cuts.values())[3:], axis=0) == 1).all()
        for length in (15, 60, 240):
            for depth in (0.5, 1.0):
                for age in (5, 1):
                    main = (
                        clock == "server" and length == 60 and depth == 0.5 and age == 5
                    )
                    legs = [
                        execution(
                            book, timestamps, qty, m.rates, length, side, depth, age
                        )
                        for side in (1, -1)
                    ]
                    z = {k: np.concatenate([a[k] for a in legs]) for k in legs[0]}
                    # Use exact quantities and the ratio of exit to entry prices.
                    direction = np.repeat([1, -1], len(t))
                    sum_ratio = 2 + z["gross"] * direction / 1e4
                    estimated = z["gross"] + z["funding"]
                    assert np.allclose(
                        (estimated - FEES[v] * sum_ratio)[z["matched"]],
                        z["net"][z["matched"]],
                    )
                    for label, idx in sets.items():
                        for cut, take in cuts.items():
                            row = dict(
                                asset=c,
                                venue=v,
                                clock=clock,
                                minutes=length,
                                depth=depth,
                                max_age=age,
                                group=label,
                                bucket=cut,
                            )
                            mask = idx & take
                            same = mask & z["same"]
                            matched = mask & z["matched"]
                            gains = z["net"][matched]
                            units = key[matched]
                            n = int(matched.sum())
                            lo, hi = bounds(gains, units, counts)
                            entered = same & z["entered"]
                            assert entered.sum() == n + int(
                                (mask & z["exit_miss"]).sum()
                            )
                            summary.append(
                                dict(
                                    **row,
                                    requested=int(mask.sum()),
                                    in_day=int(same.sum()),
                                    censored=int((mask & ~z["same"]).sum()),
                                    entered=int(entered.sum()),
                                    exit_missing=int(entered.sum() - n),
                                    matched=n,
                                    missing=int((same & z["missing"]).sum()),
                                    stale=int((same & z["stale"]).sum()),
                                    low=int((same & z["under"]).sum()),
                                    thin=int(
                                        (same & z["accepted"] & ~z["entered"]).sum()
                                    ),
                                    active=len(set(units)),
                                    positive=int((gains > 0).sum()),
                                    net=mean(gains),
                                    lo=lo,
                                    hi=hi,
                                    zero=mean(estimated[matched]),
                                    flat5=mean((estimated - 5 * sum_ratio)[matched]),
                                    extra1=mean((z["net"] - sum_ratio)[matched]),
                                    friction=mean(z["friction"][matched]),
                                    funding=mean(z["funding"][matched]),
                                )
                            )
                            if main:
                                for j, day in enumerate(intervals):
                                    sub = key == j
                                    get = sub & matched
                                    parts.append(
                                        dict(
                                            **row,
                                            day=str(day),
                                            requested=int((sub & mask).sum()),
                                            in_day=int((sub & same).sum()),
                                            entered=int((sub & entered).sum()),
                                            matched=int(get.sum()),
                                            net_sum=z["net"][get].sum(),
                                            zero_sum=estimated[get].sum(),
                                            fee_sum=z["fees"][get].sum(),
                                        )
                                    )
    return pd.DataFrame(summary), pd.DataFrame(parts)


def single(c, v):
    m = load(c, v)
    x = generate(m)
    y = venue_grid(m, v)
    prices = reprice(c, v, m, y, x)
    print(c, v, "fixed", len(prices), flush=True)
    stats, blocks = measure(c, v, m, y, x)
    dest = WORK / f"{c}_{v}"
    dest.mkdir(parents=True, exist_ok=True)
    for name, p in zip(RESULTS, (prices, stats, blocks), strict=True):
        p.to_parquet(dest / (name + ".parquet"), index=False)
    (dest / "code").write_text(signature())
    print(c, v, "audit", len(stats), flush=True)


def combine(venues):
    for a in RESULTS:
        rows = []
        for c in COINS:
            for v in venues:
                folder = WORK / f"{c}_{v}"
                assert (folder / "code").read_text() == signature()
                rows.append(pd.read_parquet(folder / f"{a}.parquet"))
        table = pd.concat(rows, ignore_index=True)
        csv(table, T / f"no_print_{a}.csv.gz")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("venues", nargs="+", choices=VENUES)
    cli.add_argument("--combine", action="store_true")
    args = cli.parse_args()
    if args.combine:
        combine(args.venues)
    else:
        for v in args.venues:
            for c in COINS:
                single(c, v)
                gc.collect()
