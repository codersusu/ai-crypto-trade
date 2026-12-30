"""Re-estimate M2 under delayed covariates, stricter costs & actual tape labels.

For an unfiltered raw candidate the label is the result at fixed reference
equity, independent of any rolling model's account or entry selection.
"""

from dataclasses import replace
import pandas as pd
import numpy as np
from common import csv
from performance import decisions, deletions
from sim import CASES, run, trade, stats, schedule
from baselines import orders
from opportunities import within
from features import recent
from ridge import load, walk
from trade_replay import TradeMarket


def contexts(x):
    return {
        "original": x,
        "lagged": x.assign(cb20=x.cb_mult_15, oi_change=x.at_oi_lag30),
        "bars_rates": x.assign(
            cb20=np.nan, us_change=np.nan, vix=np.nan, nasdaq=np.nan, oi_change=np.nan
        ),
    }


def relabel(m, d, c):
    lab = []
    for r in d.itertuples():
        t = trade(m, schedule(r, 4), c)
        assert t["status"] == "filled"
        lab.append(
            dict(
                date=r.date,
                asset=r.asset,
                side=r.side,
                **{
                    i + "_4": t[i]
                    for i in (
                        "entry_ms",
                        "exit_ms",
                        "notional",
                        "gross",
                        "net_bp",
                        "lots",
                        "net",
                    )
                },
            )
        )
    return pd.DataFrame(lab)


def main():
    x, y = load("gaps")
    d = decisions()
    market = TradeMarket(d)
    states = []
    scores = []
    accounts = []
    stored = []
    for case, base in CASES.items():
        c = replace(base, capacity="tape")
        new = relabel(market, d, c)
        states.append(new.assign(case=case))
        for mode, lab in [("minute", y), ("tape_case", new)]:
            for feed, features in contexts(recent(x, lab)).items():
                a = walk(features, lab, "M2")[0]
                z = d.assign(accept=a > 0, M2_bp=a)
                tag = dict(case=case, inputs=feed, training=mode)
                if mode == "minute" and feed == "original":
                    np.testing.assert_allclose(a, d.M2_bp, equal_nan=True, atol=1e-8)
                scores.append(
                    z[["date", "asset", "side", "M2_bp", "accept"]].assign(**tag)
                )
                for rule in ["M2_4", "M2_7", "M2_8", "M2_dual"]:
                    for span in ["test", "test_early", "late"]:
                        mask = within(d, span)
                        plans = orders(z[mask], rule)
                        changed = int((z.accept[mask] != d.accept[mask]).sum())
                        t, _ = run(market, plans, c, risk=True)
                        record = dict(**tag, period=span, rule=rule, switches=changed)
                        accounts.append(dict(**record, remove="none", **stats(t, span)))
                        if span != "test" or rule != "M2_8":
                            continue
                        stored.append(t.assign(**record))
                        for group, dates in deletions(t).items():
                            if group not in ("one", "five", "month"):
                                continue
                            v, _ = run(
                                market,
                                [p for p in plans if p.date not in dates],
                                c,
                                risk=True,
                            )
                            accounts.append(
                                dict(
                                    **record,
                                    remove=group,
                                    deleted="|".join(sorted(dates)),
                                    **stats(v, span),
                                )
                            )
                print(tag, flush=True)
    csv(accounts, "joint_clock.csv")
    csv(pd.concat(stored), "joint_trades.csv.gz")
    csv(pd.concat(scores), "joint_scores.csv.gz")
    csv(pd.concat(states), "joint_labels.csv.gz")


if __name__ == "__main__":
    main()
