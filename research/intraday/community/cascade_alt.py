"""Transfer real liquidation pressure to the fixed, point-in-time altcoin universe."""

from __future__ import annotations

import argparse
import hashlib
import numpy as np
import pandas as pd
from cascade_events import alt_triggers
from cascade_data import START, END, PERIODS, read
from altcoins import Account, SCENARIOS, measure, reconstruct, new_floors, eligible
from public_data import T
from market import csv


def match(triggers, panel, ranks):
    z = panel[["day", "symbol", "rank", "id"]]
    e = triggers.copy()
    e["day"] = e.slot // 96
    # Look up only the symbol associated with this historical rank on
    # this date. Ambiguity is defined from rows available *at that time*.
    z = z[(z["rank"] > 0) & (z.day >= START) & (z.day < END)].copy()
    ambiguous = z.duplicated(["symbol", "day"], keep=False)
    z = z.loc[~ambiguous]
    z["row"] = z.index
    e = e.merge(z, on=["symbol", "day"], how="left", validate="m:1")
    e["matched"] = e.unit_ok & e["rank"].notna() & (e.day < END)
    t = e[e.matched]
    arr = np.zeros((len(ranks) * 96, ranks.shape[1]), dtype="i1")
    i = t.slot.to_numpy(dtype=int)
    k = t["rank"].to_numpy(dtype=int) - 1
    assert (ranks[i // 96, k] == t.row.to_numpy()).all()
    arr[i, k] = t.side
    assert len(t) == np.count_nonzero(arr)
    meta = (
        e.groupby(["symbol", "unit_ok"], sort=True)
        .agg(
            episodes=("slot", "size"),
            days=("day", "nunique"),
            matched=("matched", "sum"),
        )
        .reset_index()
    )
    return arr, meta


def evaluate(a, sig):
    a.rules[:, 1] = new_floors(a.z)
    assert a.ranks.shape == (END, 36)
    totals = []
    audited = []
    days = []
    trades = []
    scheme = []
    for h in (60, 240):
        valid = np.ascontiguousarray(eligible(sig, h))
        for rule, mul in [("reverse", 1), ("continue", -1)]:
            plan = (valid * mul).astype("i1")
            scheme.append(
                dict(
                    rule=rule,
                    hold=h,
                    digest=hashlib.sha256(plan.tobytes()).hexdigest(),
                    total=int(np.count_nonzero(sig)),
                    filtered=int(np.count_nonzero(sig - plan * mul)),
                    signals=int(np.count_nonzero(plan)),
                )
            )
            for period, (start, end) in PERIODS.items():
                res = plan[start * 96 : end * 96]
                for case, config in SCENARIOS.items():
                    tag = dict(
                        asset="alts",
                        source="liquidation",
                        rule=rule,
                        hold=h,
                        period=period,
                        scenario=case,
                    )
                    trace = case == "standard"
                    d, log = a.run(plan, h, start, end, config, log=trace)
                    r = measure(d)
                    if len(d) < 365:
                        r["cagr"] = np.nan
                    metrics = dict(
                        **tag,
                        signals=int(np.count_nonzero(res)),
                        trades=r["entries"],
                        final=r["final"],
                        cagr=r["cagr"],
                        total=r["final"] / 1000 - 1,
                        drawdown=r["drawdown"],
                        stress=r["stress_dd"],
                        worst_day=r["worst_day"],
                        surplus_month=(r["final"] - 1000)
                        / (16 if period == "whole" else (5 if period == "y25" else 11)),
                    )
                    if trace:
                        f, check = reconstruct(a, plan, h, start, end, config, d, log)
                        audited.append(dict(**tag, **check))
                        days.append(
                            d[["nav", "stress_dd", "opened", "turnover"]]
                            .rename(
                                columns={"stress_dd": "stress", "opened": "entries"}
                            )
                            .assign(day=np.arange(start, end), **tag)
                        )
                        if len(f):
                            assets = f.groupby("symbol", sort=False).net.sum()
                            metrics.update(
                                instruments=len(assets),
                                winning_coins=(assets > 0).sum(),
                                outside_top5=f.net.sum() - f.net.nlargest(5).sum(),
                                outside_top_coin=f.net.sum() - assets.max(),
                                win=(f.net > 0).mean(),
                                median_bp=f.net_bp.median(),
                            )
                            if period == "whole":
                                trades.append(f.assign(**tag))
                    totals.append(metrics)
        print(h, "reconciled", flush=True)
    for name, obj in [
        ("performance", pd.DataFrame(totals)),
        ("accounting", pd.DataFrame(audited)),
        ("daily", pd.concat(days, ignore_index=True)),
        (
            "trades",
            pd.concat(trades, ignore_index=True)
            if trades
            else pd.DataFrame(columns=["asset"]),
        ),
        ("signals", pd.DataFrame(scheme)),
    ]:
        csv(
            obj, T / ("cascade_alt_" + name + (".csv.gz" if len(obj) > 400 else ".csv"))
        )


def main():
    a = Account()
    s, meta = match(alt_triggers(read()), a.z, a.ranks)
    csv(meta, T / "cascade_alt_symbols.csv")
    evaluate(a, s)


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    main()
