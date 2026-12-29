"""Compact table of predeclared restarts, including the same-market clock placebos."""

from __future__ import annotations

import argparse
import numpy as np
import pandas as pd

from orb_replay import OUT, VENUES, COINS, NY, stamp
from market import csv
from public_data import T


def run(venues):
    rows = []
    for v in venues:
        for c in COINS:
            folder = OUT / (c + "_" + v)
            assert (folder / "stamp").read_text() == stamp()
            y = pd.read_parquet(folder / "performance.parquet")
            for p, k in y.groupby("period", sort=False):
                x = k[k.window.eq(NY)].set_index("scenario")
                r = x.loc[
                    "standard",
                    "start stop days fee_bp trades signals no_capacity no_tape total final stress drawdown cagr win price execution fee paid received outside_top5".split(),
                ].to_dict()
                b = k[k.scenario.eq("standard") & ~k.window.eq(NY)]
                if v == "USDC" and p == "y2026":
                    base = pd.read_csv(T / "venue_snapshot.csv")
                    a = base[
                        (base.asset == c) & (base.venue == v) & (base.rule == "NY_ORB")
                    ].iloc[0]
                    np.testing.assert_allclose(r["final"], a.final, rtol=0, atol=1.0e-6)
                    assert r["trades"] == a.trades
                rows.append(
                    dict(
                        asset=c,
                        venue=v,
                        period=p,
                        **r,
                        **{
                            "ret_" + idx: u.total
                            for idx, u in x.iterrows()
                            if idx != "standard"
                        },
                        **{"ret_" + u.window: u.total for _, u in b.iterrows()},
                    )
                )
    csv(pd.DataFrame(rows), T / "orb_snapshot.csv")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("venues", nargs="+", choices=VENUES)
    run(p.parse_args().venues)
