"""Synchronized fixed-block max tests for 11,998 overlapping portfolios."""

import numpy as np
import pandas as pd

from rank_family import GROUPS, HOME, REF
from rank_days import L, N
from rank_data import DELAYS
from rank_execution import FEEDS
from market import csv
from public_data import T
from uncertainty import weights, logret

SCALE = 365
SIZE = 2 * len(REF) + len(GROUPS) * len(FEEDS) * len(DELAYS)
assert SIZE == 11998


def pool():
    metadata = []
    sources = []
    for f in GROUPS:
        frame = pd.read_csv(T / f"rank_family_{f}.csv.gz")
        nav = np.load(HOME / f"nav_{f}.npy", allow_pickle=False)
        assert nav.shape == (len(REF), N)
        np.testing.assert_allclose(nav[:, -1], frame.final, rtol=1e-10)
        np.testing.assert_allclose(
            nav[:, L - 1] / 1000 - 1, frame.pre, rtol=1e-10, atol=1e-10
        )
        sources.append(nav.T)
        for i, k in enumerate(REF):
            metadata.append(dict(fraction=f, source="minute", lag=60, triplet=i))
    for f, stem in ((5, "rank_second"), (25, "rank_budget")):
        d = pd.read_csv(T / f"{stem}_daily.csv.gz")
        main = d[(d.period == "whole") & (d.scenario == "net")]
        grid = main.pivot(index="day", columns=["feed", "lag"], values="nav")
        assert grid.shape == (N, len(FEEDS) * len(DELAYS))
        for feed in FEEDS:
            for lag in DELAYS:
                sources.append(grid[[(feed, lag)]].to_numpy())
                metadata.append(dict(fraction=f, source=feed, lag=lag, triplet=-1))
    prices = np.hstack(sources)
    assert prices.shape == (N, SIZE) and len(metadata) == SIZE
    return logret(prices), pd.DataFrame(metadata).assign(path=np.arange(SIZE))


def simultaneous(data, weight, *, batch=192):
    """Same lower-tail correction as uncertainty.inference, plus the upper bound.

    Keep per-replicate maxima across batches. The same row of weights selects
    the same dates for every account, even when processed in another batch.
    """
    n, k = data.shape
    m = len(weight)
    assert weight.shape == (m, n) and np.isfinite(data).all()
    point = data.mean(axis=0) * SCALE
    se = np.empty(k)
    single = np.empty(k)
    limits = np.empty((2, k))
    mx = np.full(m, -np.inf)
    mn = np.full(m, np.inf)
    for i in range(0, k, batch):
        s = slice(i, min(i + batch, k))
        x = (weight @ data[:, s]) * SCALE
        sd = x.std(axis=0, ddof=1)
        se[s] = sd
        valid = sd > 1e-13
        limits[:, s] = np.quantile(x, [0.025, 0.975], axis=0)
        single[s] = (1 + np.sum(x - point[s] >= point[s], axis=0)) / (m + 1)
        if valid.any():
            z = (x[:, valid] - point[s][valid]) / sd[valid]
            mx = np.maximum(mx, z.max(axis=1))
            mn = np.minimum(mn, z.min(axis=1))
    valid = se > 1e-13
    assert valid.any() and np.isfinite(mx).all() and np.isfinite(mn).all()
    original_sd = se.copy()
    se[~valid] = np.nan
    critical = np.quantile(mx, 0.95)
    upper_critical = np.quantile(-mn, 0.95)
    joint = (1 + m - np.searchsorted(np.sort(mx), point / se, side="left")) / (m + 1)
    return pd.DataFrame(
        dict(
            estimate=np.expm1(point),
            log_sd=original_sd,
            lower=np.where(valid, np.expm1(limits[0]), np.nan),
            upper=np.where(valid, np.expm1(limits[1]), np.nan),
            simultaneous_lower=np.expm1(point - critical * se),
            simultaneous_upper=np.expm1(point + upper_critical * se),
            p_individual=np.where(valid, single, np.nan),
            p_joint=np.where(valid, joint, np.nan),
            nonflat_days=(data != 0).sum(axis=0),
        )
    ), dict(
        days=n,
        family_size=k,
        testable=int(valid.sum()),
        replications=m,
        scale=SCALE,
        critical95=critical,
        upper_critical95=upper_critical,
    )


def main():
    daily, meta = pool()
    samples = []
    summary = []
    for period, delta in (("whole", daily), ("later", daily[L:])):
        for block in (30, 90):
            table, metrics = simultaneous(
                np.ascontiguousarray(delta), weights(len(delta), block)
            )
            stats = meta.join(table).assign(period=period, block=block)
            samples.append(stats)
            summary.append(
                dict(
                    period=period,
                    block=block,
                    **metrics,
                    positive=int((stats.estimate > 0).sum()),
                    single_positive=int((stats.p_individual < 0.05).sum()),
                    adjusted_positive=int((stats.p_joint < 0.05).sum()),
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
                        "lower",
                        "upper",
                        "p_individual",
                        "p_joint",
                        "simultaneous_lower",
                        "simultaneous_upper",
                    ]
                ].to_string(index=False),
                flush=True,
            )
    csv(pd.concat(samples), T / "rank_family_bands.csv.gz")
    csv(pd.DataFrame(summary), T / "rank_family_tests.csv")


if __name__ == "__main__":
    main()
