"""Trace stress breaches and unresolved exits on base cases and 720-day restarts."""

import argparse
import numpy as np
import pandas as pd
from panel import CAL
from evaluate import OUT, periods, write_csv
from signals import HORIZONS
from replay import Account, signal, Scenario
from accounting import reconstruct

TESTS = ["min_margin", "two_min", "all_min", "one_min"]
DAYS = ["worst_margin_days", "worst_two_days", "worst_all_days", "worst_one_days"]


def trace(a, name):
    s = signal(name)
    h = HORIZONS[name]
    cases = pd.read_parquet(OUT / f"scenarios_{name}.parquet")
    cases = cases[cases.scenario == "base"].copy()
    runs = pd.read_parquet(OUT / f"restarts_{name}.parquet").assign(period="restart")
    view = pd.concat([cases, runs], ignore_index=True)
    mask = view[TESTS].min(1) <= 0
    rows = []
    for rec in view[mask].itertuples():
        if rec.period == "restart":
            first = CAL.get_loc(pd.Timestamp(rec.start))
            stop = first + 720
        else:
            first, stop = periods(name)[rec.period]
        d, z = a.run(s, h, first, stop, log=True)
        detail = []
        reconstruct(a, s, h, first, stop, Scenario(), d, z, details=detail)
        assert len(detail) == sum(getattr(rec, k) for k in DAYS)
        np.testing.assert_allclose(
            min(x["headroom"] for x in detail), min(getattr(rec, k) for k in TESTS)
        )
        rows.extend(
            [dict(rule=name, period=rec.period, start=rec.start, **x) for x in detail]
        )
    frame = pd.DataFrame(rows)
    frame.to_parquet(OUT / f"breach_{name}.parquet", index=False)
    print(name, len(frame), flush=True)


def collate():
    g = pd.concat(
        [pd.read_parquet(OUT / f"breach_{n}.parquet") for n in HORIZONS],
        ignore_index=True,
    )
    if len(g):
        print(
            g.groupby(["test", "largest_symbol", "day"]).headroom.agg(["size", "min"])
        )
    write_csv(g, "breaches")
    trades = pd.concat(
        [pd.read_parquet(OUT / f"trades_{n}.parquet") for n in HORIZONS],
        ignore_index=True,
    )
    t = trades[trades.terminal].copy()
    for col in ["start", "end"]:
        t[col] = CAL[0] + pd.to_timedelta(t[col], unit="min")
    write_csv(t, "terminal")
    print("unresolved", len(t), t.symbol.unique())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rules", nargs="+", choices=HORIZONS, default=list(HORIZONS))
    p.add_argument("--collate", action="store_true")
    args = p.parse_args()
    if args.collate:
        collate()
    else:
        account = Account()
        for rule in args.rules:
            trace(account, rule)
