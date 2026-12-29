"""Fixed budget comparison, conditioned on selecting the three ranks.

No relaxation of trade participation or additional borrowing. Compare every
unchanged submission to the pre-existing ledger before testing a bigger order.
"""

import numpy as np
import pandas as pd

from rank_replay import evaluate
from rank_days import Account, PERIODS
from rank_data import candidates, DELAYS
from rank_execution import FEEDS, schedule, tape
from legacy import new_floors
from public_data import T
from market import csv


def read(key):
    return pd.read_csv(
        T / f"rank_second_{key}.csv.gz", keep_default_na=False, na_values=[""]
    )


def reconcile(summary, trades, x, old):
    for k, v in summary.items():
        if isinstance(v, str):
            assert x[k] == v
        else:
            np.testing.assert_allclose(v, x[k], rtol=1e-10, atol=2e-8, err_msg=k)
    if summary["scenario"] != "net":
        return 0
    pd.testing.assert_frame_equal(
        trades.reset_index(drop=True),
        old.reset_index(drop=True),
        check_dtype=False,
        check_exact=False,
        atol=2e-8,
        rtol=1e-10,
    )
    return len(trades)


def main():
    a = Account()
    a.rules[:, 1] = new_floors(a.z)
    x = candidates(a)
    refs = read("performance").set_index(
        ["feed", "lag", "period", "scenario"], drop=False
    )
    base = read("orders").groupby(["feed", "lag", "period"])
    cases, orders, daily = [], [], []
    loaded = None
    grid = {}
    for feed in FEEDS:
        raw = feed != "aggregate"
        if loaded != raw:
            grid.clear()
            grid = tape(x, raw=raw)
            loaded = raw
        for lag in DELAYS:
            events = schedule(a, x, grid, feed, lag)
            for period in ("whole", "late"):
                p, q = PERIODS[period]
                for scene in ("net", "stress", "adverse"):
                    args = (a, events, feed, lag, period, p, q, scene)
                    old, prev, _ = evaluate(*args)
                    key = feed, lag, period
                    n = reconcile(
                        old, prev, refs.loc[key + (scene,)], base.get_group(key)
                    )
                    r, new, path = evaluate(*args, allocation=(0.25, 0.75))
                    r.update(
                        single=0.25,
                        cap=0.75,
                        replicated=n,
                        prior_final=old["final"],
                        prior_turnover=old["turnover"],
                        prior_stress=old["stress"],
                        prior_ratio=old["peak_ratio"],
                        prior_short=old["partial"],
                        prior_unresolved=old["unresolved"],
                        prior_outside_top5=old["outside_top5"],
                        flags=int(r["peak_ratio"] > 1 or r["unresolved"] > 0),
                        request_value=(new.requested * new.ref * new.step).sum(),
                        allocation_value=(new.units * new.ref * new.step).sum(),
                    )
                    assert (new.budget <= new.prior_nav * 0.25 + 1e-8).all()
                    sent = new.groupby("entry").agg(
                        used=("budget", "sum"), prev=("prior_nav", "first")
                    )
                    assert (sent.used <= sent.prev * 0.75 + 1e-8).all()
                    cases.append(r)
                    if scene == "net":
                        orders.append(new)
                        daily.append(path)
            print(
                feed, lag, "reconciled", sum(r["replicated"] for r in cases), flush=True
            )
    table = pd.DataFrame(cases)
    assert len(table) == 90
    print(
        table.query("lag==62 and scenario=='net'")[
            [
                "feed",
                "period",
                "entered",
                "partial",
                "final",
                "stress",
                "peak_ratio",
                "unresolved",
                "outside_top5",
            ]
        ].to_string(index=False),
        flush=True,
    )
    for name, obj in (
        ("performance", table),
        ("orders", pd.concat(orders)),
        ("daily", pd.concat(daily)),
    ):
        csv(obj, T / f"rank_budget_{name}.csv.gz")


if __name__ == "__main__":
    main()
