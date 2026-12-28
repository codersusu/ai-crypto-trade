"""Audit actual fills by historical listing identity and lagged daily rank.

The final-date group is descriptive only. Removing these trades after the
fact would change equity, capacity, and opportunities and is not a backtest.
"""

import numpy as np
import pandas as pd
from archive import TABLE, universe
from evaluate import write_csv
from panel import CAL


def membership(trades, admissions):
    f = trades.copy()
    f["day"] = CAL[f.start.to_numpy() // 1440]
    f["exit_day"] = CAL[f.end.to_numpy() // 1440]
    rank = admissions.set_index(["execution", "symbol"])["rank"]
    for field, col in [("day", "entry_rank"), ("exit_day", "exit_rank")]:
        idx = pd.MultiIndex.from_frame(f[[field, "symbol"]])
        f[col] = rank.reindex(idx).values
    assert f.entry_rank.notna().all()
    f["outside_at_exit"] = f.exit_rank.isna()
    f["cross_day"] = f.day != f.exit_day
    assert (~f.outside_at_exit | f.cross_day).all()
    final = admissions[admissions.execution == admissions.execution.max()].symbol
    f["last36"] = f.symbol.isin(final)
    f["old_listing"] = f.symbol.str.endswith("@")
    return f


def summarize(trades):
    x = membership(trades, universe())
    groups = ["rule", "period", "old_listing", "last36"]
    a = (
        x.groupby(groups, sort=True)
        .agg(
            entries=("start", "size"),
            days=("day", "nunique"),
            identities=("symbol", "nunique"),
            entry_usdt=("entry_usdt", "sum"),
            median_rank=("entry_rank", "median"),
            cross_day=("cross_day", "sum"),
            outside_at_exit=("outside_at_exit", "sum"),
            terminal=("terminal", "sum"),
            net=("net", "sum"),
            fund=("fund", "sum"),
            frictions=("cost", "sum"),
            execution_loss=("shortfall", "sum"),
        )
        .reset_index()
    )
    a["share_of_entries"] = a.entries / a.groupby(["rule", "period"]).entries.transform(
        "sum"
    )
    a["net_bp"] = a.net / a.entry_usdt * 10000
    np.testing.assert_allclose(
        a.groupby(["rule", "period"]).net.sum().sort_index(),
        trades.groupby(["rule", "period"]).net.sum().sort_index(),
        atol=1e-8,
    )
    return a


if __name__ == "__main__":
    a = summarize(pd.read_csv(TABLE / "trades.csv.gz"))
    write_csv(a, "listing_exposure")
    print(
        a.groupby(["period", "last36", "old_listing"])[
            ["entries", "entry_usdt", "cross_day", "outside_at_exit", "terminal"]
        ].sum()
    )
