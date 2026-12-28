"""After-the-fact execution decomposition with the original 14 signals held fixed.

A first print is unattainable on demand and a full minute VWAP requires ideal
scheduling. The 3 x 3 comparison diagnoses costs, not new competing strategies.
"""

import argparse
import numpy as np
import pandas as pd
from accounting import reconstruct
from replay import Account, Scenario, signal
from evaluate import periods, measure, OUT, write_csv
from signals import HORIZONS

REF = {"first": dict(first_print=True), "vwap": dict(vwap_only=True), "adverse": {}}
EQUIV = {("first", 0): "idealized", ("adverse", 5): "fee_only", ("adverse", 12): "base"}


def replay_costs(a, name):
    primary = signal(name)
    h = HORIZONS[name]
    compare = pd.read_parquet(OUT / f"scenarios_{name}.parquet").set_index(
        ["period", "scenario"]
    )
    rows = []
    for p, (start, stop) in periods(name).items():
        for ref, params in REF.items():
            for fee in (0, 5, 12):
                case = Scenario(bps=fee, **params)
                verify = ref == "vwap" and fee == 5
                d, z = a.run(primary, h, start, stop, case, log=verify)
                stats = measure(d)
                if verify:
                    _, check = reconstruct(a, primary, h, start, stop, case, d, z)
                    assert check["nav_diff"] < 2e-7 and check["stress_diff"] < 2e-7
                source = EQUIV.get((ref, fee))
                if source and (p, source) in compare.index:
                    original = compare.loc[p, source]
                    for k in (
                        "final",
                        "entries",
                        "drawdown",
                        "one_min",
                        "friction",
                        "shortfall",
                    ):
                        np.testing.assert_allclose(
                            stats[k], original[k], rtol=0, atol=1e-8
                        )
                row = dict(rule=name, period=p, reference=ref, bps=fee)
                row.update(
                    {
                        k: stats[k]
                        for k in (
                            "cagr",
                            "final",
                            "drawdown",
                            "entries",
                            "entry_days",
                            "last_entry",
                            "price",
                            "turnover",
                            "friction",
                            "shortfall",
                            "receipts",
                            "payments",
                            "penalty",
                            "forced",
                            "breakeven_bps",
                            "net_per_side_bp",
                            "one_min",
                        )
                    }
                )
                rows.append(row)
    data = pd.DataFrame(rows)
    data.to_parquet(OUT / f"prices_{name}.parquet", index=False)
    print(
        name, data.query("period=='late' and bps==5").cagr.round(4).tolist(), flush=True
    )
    return data


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rules", nargs="+", choices=HORIZONS, default=list(HORIZONS))
    p.add_argument("--collate", action="store_true")
    args = p.parse_args()
    if args.collate:
        x = pd.concat([pd.read_parquet(OUT / f"prices_{n}.parquet") for n in HORIZONS])
        write_csv(x, "price_checks")
    else:
        account = Account()
        for rule in args.rules:
            replay_costs(account, rule)
