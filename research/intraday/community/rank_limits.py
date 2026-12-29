"""Enumerate the complete prespecified rank-triplet reference distribution.

The portfolio masks overlap. Percentiles summarize sensitivity, not p-values.
"""

from itertools import combinations
from math import comb
import numpy as np
import pandas as pd

from rank_days import L, Account, CASES, signal, new_floors
from public_data import T
from market import csv
from uncertainty import inference, weights, logret

BASE = (6, 18, 36)
REF = list(combinations(range(3, 37), 3))
assert len(REF) == comb(34, 3) == 5984


def loop():
    a = Account()
    a.rules[:, 1] = new_floors(a.z)
    assert set(a.z.symbol.to_numpy()[a.ranks[:, :2]].ravel()) == {"BTC", "ETH"}
    source = signal("BASIS")
    plan = np.zeros_like(source, order="C")
    bank = {k: source[:, k - 1].copy() for k in range(3, 37)}
    results = []
    for i, triplet in enumerate(REF, 1):
        for k in triplet:
            plan[:, k - 1] = bank[k]
        d, _ = a.run(plan, 240, case=CASES["standard"])
        for k in triplet:
            plan[:, k - 1] = 0
        split = d.nav.iloc[L - 1]
        final = d.nav.iloc[-1]
        results.append(
            dict(
                rank1=triplet[0],
                rank2=triplet[1],
                rank3=triplet[2],
                source=triplet == BASE,
                final=final,
                stress=d.stress_dd.max(),
                pre=split / 1000 - 1,
                later=final / split - 1,
                whole=final / 1000 - 1,
                entries=int(d.opened.sum()),
                days=int((d.opened > 0).sum()),
            )
        )
        if i % 200 == 0 or i in (1, 10, len(REF)):
            print("groups", i, flush=True)
    full = pd.DataFrame(results)
    prior = pd.read_csv(T / "rank_performance.csv.gz")
    row = prior.query(
        "rule=='BASIS' and cohort=='sample' and scope=='all' and period=='whole' and scenario=='standard'"
    ).iloc[0]
    assert abs(full.loc[full.source, "final"].item() - row.final) < 1e-6
    return full


def summary(df):
    trained = df.pre.rank(pct=True, method="average") > 0.9
    out = []
    for name, p in (
        ("all", df),
        ("pre_top_tenth", df[trained]),
        ("pre_other", df[~trained]),
    ):
        for field in ("whole", "pre", "later"):
            x = p[field]
            q = x.quantile([0.05, 0.25, 0.5, 0.75, 0.95])
            base = df.loc[df.source, field].item()
            out.append(
                dict(
                    portfolios=name,
                    window=field,
                    groups=len(x),
                    benchmark=base,
                    below=(x < base).sum(),
                    at=(x == base).sum(),
                    above=(x > base).sum(),
                    positive=(x > 0).sum(),
                    p05=q.loc[0.05],
                    p25=q.loc[0.25],
                    median=q.loc[0.5],
                    p75=q.loc[0.75],
                    p95=q.loc[0.95],
                    mean=x.mean(),
                    pre_later_spearman=p.pre.corr(p.later, method="spearman"),
                )
            )
    return pd.DataFrame(out)


def intervals():
    x = pd.read_csv(T / "rank_daily.csv.gz")
    x = x[x.scope.eq("all")]
    out = []
    for p, g in x.groupby("period"):
        daily = g.pivot(
            index="day", columns=["rule", "cohort"], values="nav"
        ).sort_index()
        assert daily.shape[1] == 12
        diff = logret(daily.to_numpy())
        for size in (30, 90):
            table = inference(diff, len(daily), size, weights(len(daily), size))
            out.append(daily.columns.to_frame(index=False).assign(period=p).join(table))
    return pd.concat(out, ignore_index=True)


if __name__ == "__main__":
    df = loop()
    csv(df, T / "rank_triplets.csv.gz")
    csv(summary(df), T / "rank_distribution.csv")
    csv(intervals(), T / "rank_bands.csv")
