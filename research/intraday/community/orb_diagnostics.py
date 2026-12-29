"""Synchronized calendar controls and exact intersection of ORB decisions."""

from __future__ import annotations

from itertools import combinations
import numpy as np
import pandas as pd

from orb_replay import NY, COINS, VENUES, periods
from public_data import T
from market import csv
from uncertainty import weights, logret, inference


def intervals(data, reps=5000):
    out = []
    for p, r in data.groupby("period"):
        y = r.pivot(
            index="day", columns=["asset", "venue", "window"], values="nav"
        ).sort_index()
        start, end = periods()[p]
        np.testing.assert_array_equal(y.index, np.arange(start, end))
        ret = pd.DataFrame(logret(y.to_numpy()), columns=y.columns, index=y.index)
        states = []
        diffs = []
        for c, v, name in ret:
            core = ret[c, v, NY]
            is_cash = name == NY
            states.append(
                dict(period=p, asset=c, venue=v, against="cash" if is_cash else name)
            )
            diffs.append(
                core.to_numpy() if is_cash else (core - ret[c, v, name]).to_numpy()
            )
        a = np.array(diffs).T
        for block in (30, 90):
            w = weights(len(y), block, reps)
            res = inference(a, len(y), block, w)
            out.append(pd.concat([pd.DataFrame(states), res], axis=1))
    return pd.concat(out, ignore_index=True)


def overlaps(signals, trades):
    rows = []
    for c in COINS:

        def slice_ny(df, v):
            y = df[(df.asset == c) & (df.venue == v) & (df.window == NY)].copy()
            y["minute"] = y.minute.astype(int)
            assert y.minute.is_unique
            return y.set_index("minute").sort_index()

        for v1, v2 in combinations(VENUES, 2):
            first, second = [slice_ny(signals, v) for v in (v1, v2)]
            x, y = [slice_ny(trades, v) for v in (v1, v2)]
            for p, (i, j) in periods().items():

                def subset(t):
                    return t.loc[(t.index >= i * 1440) & (t.index < j * 1440)]

                f, s = subset(first), subset(second)
                a, b = subset(x), subset(y)
                common = a.index.intersection(b.index)
                u, v = a.loc[common], b.loc[common]
                net_a = (u.after - u.before) / u.turnover * 2e4
                net_b = (v.after - v.before) / v.turnover * 2e4
                rows.append(
                    dict(
                        asset=c,
                        period=p,
                        left=v1,
                        right=v2,
                        signals_left=len(f),
                        signals_right=len(s),
                        shared_signal=len(f.index.intersection(s.index)),
                        union_signal=len(f.index.union(s.index)),
                        fills_left=len(a),
                        fills_right=len(b),
                        shared_fill=len(common),
                        win_agreement=(np.sign(net_a) == np.sign(net_b)).mean(),
                        corr=net_a.corr(net_b) if len(common) > 2 else np.nan,
                        net_left_bp=net_a.mean(),
                        net_right_bp=net_b.mean(),
                        exit_same_second=int((u.exit == v.exit).sum()),
                        exit_same_cause=int((u.reason == v.reason).sum()),
                        med_abs_entry_diff_bp=np.median(
                            np.abs(u.entry_px / v.entry_px - 1)
                        )
                        * 1e4
                        if len(u)
                        else np.nan,
                    )
                )
    return pd.DataFrame(rows)


def run():
    def read(label):
        return pd.read_csv(T / f"orb_{label}.csv.gz")

    info = intervals(read("daily"))
    pair = overlaps(read("signals"), read("tickets"))
    # Independent loader and shifted origin must reproduce the registered 2026 run.
    v = pd.read_csv(T / "venue_snapshot.csv")
    v = v[v.rule.eq("NY_ORB") & v.venue.isin(("USDT", "USDC"))]
    perf = read("performance")
    t = perf[
        (perf.window == NY) & (perf.period == "y2026") & (perf.scenario == "standard")
    ]
    q = v.merge(t, on=["asset", "venue"], suffixes=("_base", "_new"), validate="1:1")
    assert len(q) == 4
    for name in ("trades", "final", "stress", "total", "turnover"):
        np.testing.assert_allclose(
            q[name + "_base"], q[name + "_new"], rtol=0, atol=1e-6
        )
    csv(pair, T / "orb_overlap.csv")
    csv(info, T / "orb_uncertainty.csv.gz")


if __name__ == "__main__":
    run()
