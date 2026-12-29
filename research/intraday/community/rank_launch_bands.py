"""Date-matched simultaneous inference for the publicly documented input windows."""

import numpy as np
import pandas as pd

from rank_days import N
from rank_launch import path, starts
from rank_family import REF, GROUPS
from rank_execution import FEEDS
from rank_data import DELAYS
from rank_family_bands import simultaneous, SIZE
from uncertainty import logret, weights
from public_data import T
from market import csv


BLOCKS = (30, 90)


def inputs(period, first, bench, accounts):
    ids = []
    data = []
    for f in GROUPS:
        values = np.load(path(period, f), allow_pickle=False)
        assert values.shape == (len(REF), N - first)
        sample = bench[(bench.period == period) & (bench.fraction == f)].sort_values(
            "triplet"
        )
        assert list(sample.triplet) == list(range(len(REF)))
        np.testing.assert_allclose(values[:, -1], sample.final, rtol=1e-10)
        data.append(values.T)
        ids.extend((f, "minute", 60, i) for i in range(len(REF)))
    for f in GROUPS:
        frame = accounts[f]
        d = frame[(frame.period == period) & (frame.scenario == "net")]
        grid = d.pivot(index="day", columns=["feed", "lag"], values="nav")
        assert list(grid.index) == list(range(first, N))
        for feed in FEEDS:
            for lag in DELAYS:
                data.append(grid[[(feed, lag)]].to_numpy())
                ids.append((f, feed, lag, -1))
    paths = np.hstack(data)
    assert paths.shape == (N - first, SIZE)
    meta = pd.DataFrame(ids, columns=["fraction", "source", "lag", "triplet"])
    assert not meta.duplicated().any()
    return meta, logret(paths)


def main():
    periods = starts()
    bench = pd.read_csv(T / "rank_launch_controls.csv.gz")
    accounts = {f: pd.read_csv(T / f"rank_launch_{f}_daily.csv.gz") for f in GROUPS}
    summary = []
    result = []
    tests = len(periods) * len(BLOCKS)
    for label, first in periods.items():
        meta, changes = inputs(label, first, bench, accounts)
        for block in BLOCKS:
            estimates, info = simultaneous(
                np.ascontiguousarray(changes), weights(N - first, block)
            )
            stats = meta.join(estimates).assign(period=label, block=block)
            stats["p_across_windows"] = (tests * stats.p_joint).clip(upper=1)
            summary.append(
                dict(
                    period=label,
                    block=block,
                    **info,
                    positive=int((stats.estimate > 0).sum()),
                    individual=int((stats.p_individual < 0.05).sum()),
                    joint=int((stats.p_joint < 0.05).sum()),
                    across=int((stats.p_across_windows < 0.05).sum()),
                    lower_positive=int((stats.simultaneous_lower > 0).sum()),
                    lower_target=int((stats.simultaneous_lower >= 0.5).sum()),
                    upper_target=int((stats.simultaneous_upper >= 0.5).sum()),
                )
            )
            print(summary[-1], flush=True)
            print(
                stats.query("source=='aggregate' and lag==62")[
                    [
                        "fraction",
                        "estimate",
                        "p_individual",
                        "p_joint",
                        "p_across_windows",
                        "simultaneous_lower",
                        "simultaneous_upper",
                    ]
                ].to_string(index=False),
                flush=True,
            )
            result.append(stats)
    csv(pd.DataFrame(summary), T / "rank_launch_tests.csv")
    csv(pd.concat(result, ignore_index=True), T / "rank_launch_bands.csv.gz")


if __name__ == "__main__":
    main()
