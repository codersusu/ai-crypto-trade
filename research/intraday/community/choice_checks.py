"""Post-hoc descriptive check of whether activity explains rank persistence."""

from __future__ import annotations

from itertools import combinations
import numpy as np
import pandas as pd

from public_data import T
from market import csv
from uncertainty import weights, logret, inference


def monthly(g):
    """No sorting, filtering or pairing by forward activity or performance."""
    g = g.sort_values("rank")
    labels = ("all", "same_contract", "near_count")
    pairs = {k: [] for k in labels}
    for a, b in combinations(g.itertuples(), 2):
        assert a.rank < b.rank and a.final >= b.final
        if a.final == b.final:
            continue
        peers = ["all"]
        if a.symbol == b.symbol:
            peers.append("same_contract")
            if max(a.trades, b.trades) * 4 <= min(a.trades, b.trades) * 5:
                peers.append("near_count")
        for peer in peers:
            pairs[peer].append((a.next_final - 1000, b.next_final - 1000))
    z = {}
    for k in ("first", "middle", "last"):
        d = g[g.bucket.eq(k)]
        z.update(
            {
                k + "_n": len(d),
                k + "_past_median": d.trades.median(),
                k + "_next_median": d.next_trades.median(),
                k + "_next_net": d.next_final.mean() - 1000,
            }
        )
    for k in labels:
        a = np.array(pairs[k], float).reshape(-1, 2)
        d = a[:, 0] - a[:, 1]
        z.update(
            {
                k + "_pairs": len(d),
                k + "_share": np.mean(d > 0) if len(d) else np.nan,
                k + "_high": a[:, 0].mean() if len(d) else np.nan,
                k + "_low": a[:, 1].mean() if len(d) else np.nan,
                k + "_gap": d.mean() if len(d) else np.nan,
            }
        )
    return z


def run():
    x = pd.read_csv(T / "choice_comparison.csv.gz", float_precision="round_trip")
    q = pd.read_csv(T / "choice_scores.csv.gz", float_precision="round_trip")
    cols = ["month", "symbol", "rule"]
    m = x.merge(q[cols + ["trades", "final"]], on=cols, how="left", validate="1:1")
    assert (
        len(m) == len(x) == 794 and m.trades.min() >= 10 and m.month.lt("2026-12").all()
    )
    np.testing.assert_array_equal(m.final, m.train_final)
    a = pd.DataFrame(
        [dict(month=tag, **monthly(group)) for tag, group in m.groupby("month")]
    )
    assert len(a) == 23
    original = pd.read_csv(T / "choice_summary.csv")
    np.testing.assert_array_equal(a.month, original.month)
    for k in ("first", "middle", "last"):
        np.testing.assert_allclose(
            a[k + "_next_net"] + 1000, original[k + "_avg"], atol=1.0e-7
        )
        np.testing.assert_array_equal(a[k + "_n"], original[k + "_n"])
    daily = pd.read_csv(T / "choice_daily.csv.gz").pivot(
        index="date", columns="scenario", values="nav"
    )
    assert daily.shape == (699, 6)
    r = logret(daily.to_numpy())
    out = []
    for block in (30, 90):
        t = inference(r, 365, block, weights(len(daily), block))
        assert np.isfinite(t.estimate).all()
        t["scenario"] = daily.columns
        out.append(t)
    csv(a, T / "choice_frequency.csv")
    csv(pd.concat(out, ignore_index=True), T / "choice_bands.csv")
    for k in ("first", "middle", "last"):
        print(
            k,
            a[k + "_past_median"].median(),
            a[k + "_next_median"].median(),
            a[k + "_next_net"].mean(),
        )
    for k in ("all", "same_contract", "near_count"):
        d = a[k + "_gap"]
        print(
            k,
            d.count(),
            d.gt(0).sum(),
            a[k + "_pairs"].sum(),
            d.mean(),
            a[k + "_high"].mean(),
            a[k + "_low"].mean(),
        )


if __name__ == "__main__":
    run()
