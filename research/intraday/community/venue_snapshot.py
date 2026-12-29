"""Compact all-rule table as each market finishes, including non-winners."""

import argparse
import pandas as pd

from venues import PERIODS, VENUES, COINS, root, stamp_file, stamp, conversions
from public_data import T
from market import csv


def run(markets):
    records = []
    fx = conversions()
    for v in markets:
        for c in COINS:
            folder = root(c, v)
            assert stamp_file(folder).read_text() == stamp()
            f = pd.read_parquet(folder / "performance.parquet")
            audit = pd.read_parquet(folder / "accounting.parquet")
            assert (f.status == audit.status).all()
            assert (
                audit.loc[audit.status == "closed"].filter(regex="_error$").max()
                < 1.0e-6
            ).all()
            for rule, g in f.groupby("rule"):
                y = g.loc[g.period == "year"].set_index("scenario")
                primary = y.loc["standard"]
                p = g.loc[g.scenario == "standard"].set_index("period")
                assert set(p.index) == set(PERIODS)
                records.append(
                    dict(
                        venue=v,
                        asset=c,
                        rule=rule,
                        status=primary.status,
                        trades=primary.trades,
                        days=primary.days,
                        turnover=primary.turnover,
                        price=primary.price,
                        funding=primary.received - primary.paid,
                        fees=primary.fee,
                        execution=primary.execution,
                        final=primary.final,
                        total=primary.total,
                        overlay=primary.final * (fx["year"] if v == "USDC" else 1.0),
                        drawdown=primary.drawdown,
                        stress=primary.stress,
                        median_minutes=primary.median_minutes,
                        excluding_best5=primary.outside_top5,
                        per_side=primary.all_in_budget_bp,
                        h1=p.total["h1"],
                        h2=p.total["h2"],
                        **{
                            "return_" + k: r.total
                            for k, r in y.iterrows()
                            if k != "standard"
                        },
                    )
                )
    csv(pd.DataFrame(records), T / "venue_snapshot.csv")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("markets", nargs="+", choices=VENUES)
    run(p.parse_args().markets)
