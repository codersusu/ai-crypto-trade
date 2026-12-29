"""Reconcile released USDC paths against mark-only repairs. For the
before snapshot use the cache and tables of Git revision 77fe14c.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from public_data import CACHE, T
from spot import save

BASELINE = "mark_before.csv.gz"
FAMILIES = ("venues", "grid", "orb", "closing")
ID = ["family", "asset", "period", "variant", "scenario"]


def get(root, tables, family):
    if family == "closing":
        x = pd.read_csv(tables / "closing_usdc_accounts.csv.gz")
        y = pd.read_csv(tables / "closing_usdc_ledger.csv.gz")
        keys = ["asset", "period", "clock", "rule", "scenario"]
    else:

        def data(name):
            return pd.concat(
                [
                    pd.read_parquet(root / family / (c + "_USDC") / (name + ".parquet"))
                    for c in ("BTC", "ETH")
                ],
                ignore_index=True,
            )

        x = data("performance")
        y = data("accounting")
        keys = ["asset", "period", "window" if family == "orb" else "rule", "scenario"]
    assert x.venue.eq("USDC").all()
    z = x.merge(
        y[keys + ["movement_hash"]],
        on=keys,
        validate="1:1",
        how="outer",
        indicator=True,
    )
    assert z["_merge"].eq("both").all()
    if family == "closing":
        z["variant"] = z.clock + "_" + z.rule
    else:
        z["variant"] = z["window" if family == "orb" else "rule"]
    z["family"] = family
    if "funding" not in z:
        z["funding"] = z.received - z.paid
    return z[
        ID + ["movement_hash", "final", "funding", "drawdown", "stress", "min_buffer"]
    ]


def consolidate(cache, tables):
    out = pd.concat([get(cache, tables, k) for k in FAMILIES], ignore_index=True)
    assert not out[ID].isna().any().any() and not out.duplicated(ID).any()
    return out.sort_values(ID, ignore_index=True)


def compare(old, new):
    a = old.merge(
        new, on=ID, how="outer", validate="1:1", indicator=True, suffixes=("_old", "")
    )
    assert a["_merge"].eq("both").all()
    out = []
    for (family, asset), g in a.groupby(["family", "asset"], sort=True):
        row = dict(
            family=family,
            asset=asset,
            paths=len(g),
            priced=int(g.final.notna().sum()),
            changed_closure=int((g.final_old.isna() != g.final.isna()).sum()),
            changed_orders=int(
                (g.movement_hash_old.fillna("-") != g.movement_hash.fillna("-")).sum()
            ),
        )
        for key in ["final", "funding", "drawdown", "stress", "min_buffer"]:
            delta = (g[key] - g[key + "_old"]).abs()
            row["changed_" + key] = int((delta > 1e-7).sum())
            row["max_" + key] = (
                0.0 if np.isclose(delta.max(), 0, atol=1e-7) else delta.max()
            )
        out.append(row)
    save(out, "mark_impact.csv")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--baseline-cache", type=Path)
    p.add_argument("--baseline-tables", type=Path)
    args = p.parse_args()
    if args.baseline_cache:
        assert args.baseline_tables
        x = consolidate(args.baseline_cache, args.baseline_tables)
        save(x, BASELINE)
        print(len(x), "USDC paths")
    else:
        compare(pd.read_csv(T / BASELINE), consolidate(CACHE, T))
