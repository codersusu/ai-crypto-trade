"""Immediately inspect year-start accounts and the short sample of depth checks."""

from __future__ import annotations

import argparse
import pandas as pd
from grid_books import (
    BASE,
    stamp,
    check_depth,
    summarise,
    archived,
    days,
    COINS,
    VENUES,
)
from market import csv
from public_data import T


def run(venues):
    frame, g, _ = archived("local", days())
    results = []
    for c in COINS:
        for v in venues:
            y = summarise(check_depth(c, v, frame, g), False)
            folder = BASE / (c + "_" + v)
            assert (folder / "stamp").read_text() == stamp()
            p = pd.read_parquet(folder / "performance.parquet")
            p = p[p.period == "year"]
            for rule, x in p.groupby("rule"):
                a = x.set_index("scenario")
                r = a.loc[
                    "standard",
                    [
                        "status",
                        "entries",
                        "paired",
                        "paired_win",
                        "forced",
                        "cross",
                        "paired_net",
                        "forced_net",
                        "cross_net",
                        "final",
                        "stress",
                        "median_minutes",
                        "current_fills",
                        "maker",
                        "fees",
                        "impact",
                        "funding",
                        "partial",
                        "cancel_risk",
                        "ambiguous",
                    ],
                ].to_dict()
                b = y[y.rule == rule]
                assert (
                    r["status"] != "closed"
                    or abs(
                        r["paired_net"]
                        + r["forced_net"]
                        + r["cross_net"]
                        + 1000
                        - r["final"]
                    )
                    < 1e-6
                )
                results.append(
                    dict(
                        asset=c,
                        venue=v,
                        rule=rule,
                        **r,
                        **{
                            "return_" + k: row.total
                            for k, row in a.iterrows()
                            if row.status == "closed"
                        },
                        sampled_orders=b.orders.sum(),
                        fresh=b.observed.sum(),
                        cross_at_post=b.crossed.sum(),
                    )
                )
    csv(pd.DataFrame(results), T / "grid_snapshot.csv")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("venues", nargs="+", choices=VENUES)
    run(p.parse_args().venues)
