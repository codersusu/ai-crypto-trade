"""Reprice the same 30 second-based models from fresh publication cutoffs."""

import pandas as pd

from rank_launch import starts
from rank_days import N, CAL, Account, new_floors
from rank_data import candidates, DELAYS
from rank_execution import ALLOCATION, FEEDS, tape, schedule
from rank_replay import evaluate
from market import csv
from public_data import T


ALLOCATIONS = {5: ALLOCATION, 25: (0.25, 0.75)}


def main():
    a = Account()
    a.rules[:, 1] = new_floors(a.z)
    assert a.direct is not None
    signals = candidates(a)
    results, orders, daily = [], [], []
    grid = {}
    for feed in FEEDS:
        if feed != "aggressor":
            grid.clear()
            grid = tape(signals, raw=feed == "raw")
        for lag in DELAYS:
            events = schedule(a, signals, grid, feed, lag)
            for label, first in starts().items():
                for fraction, allocation in ALLOCATIONS.items():
                    r, x, y = evaluate(
                        a,
                        events,
                        feed,
                        lag,
                        label,
                        first,
                        N,
                        "net",
                        allocation=allocation,
                    )
                    results.append(
                        dict(
                            fraction=fraction,
                            start=CAL[first].date(),
                            last=CAL[-1].date(),
                            **r,
                        )
                    )
                    orders.append(x.assign(fraction=fraction))
                    daily.append(y.assign(fraction=fraction))
            print(feed, lag, len(results), flush=True)
    records = pd.DataFrame(results)
    log = pd.concat(orders, ignore_index=True)
    paths = pd.concat(daily, ignore_index=True)
    assert len(records) == 90
    print(
        records.query("lag==62 and feed=='aggregate'")[
            [
                "period",
                "fraction",
                "days",
                "entered",
                "gross",
                "funding",
                "final",
                "stress",
                "cagr",
                "outside_top5",
            ]
        ].to_string(index=False),
        flush=True,
    )
    for pct in ALLOCATIONS:
        for name, frame in [
            ("performance", records),
            ("orders", log),
            ("daily", paths),
        ]:
            selected = frame[frame.fraction == pct]
            csv(selected, T / f"rank_launch_{pct}_{name}.csv.gz")


if __name__ == "__main__":
    main()
