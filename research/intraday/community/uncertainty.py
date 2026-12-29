"""Simultaneous one-sided lower bounds for the registered strategy families.

Sample entire synchronized UTC days in circular blocks. The max statistic
uses each path's bootstrap SD, not a resampled Sharpe ratio or IID trades.
Cash with no variation receives no p-value or inferential lower bound.
"""

from __future__ import annotations

import argparse
import numpy as np
import pandas as pd

from channels import DATES, SLOW
from recipes import SOURCE_DATES
from public_data import T
from market import csv

SEED = 20261229
B = 5000
KEYS = ["asset", "venue", "rule"]


def weights(n, block, reps=B):
    rng = np.random.default_rng(SEED)
    origins = rng.integers(0, n, (reps, (n + block - 1) // block))
    sample = ((origins[:, :, None] + np.arange(block)) % n).reshape(reps, -1)[:, :n]
    matrix = np.zeros((reps, n), dtype=float)
    np.add.at(matrix, (np.arange(reps)[:, None], sample), 1.0)
    assert (matrix.sum(axis=1) == n).all()
    return matrix / n


def logret(nav):
    assert np.isfinite(nav).all() and (nav > 0).all()
    return np.diff(np.log(np.vstack([np.full(nav.shape[1], 1000.0), nav])), axis=0)


def inference(data, scale, block, weight):
    n, k = data.shape
    assert weight.shape[1] == n and weight.shape[0] > 0
    assert np.isfinite(data).all()
    point = data.mean(axis=0) * scale
    samples = weight @ data * scale
    sd = samples.std(axis=0, ddof=1)
    valid = sd > 1.0e-13
    std = np.where(valid, sd, np.nan)
    residual = (samples - point) / std
    if valid.any():
        highest = residual[:, valid].max(axis=1)
        critical = np.quantile(highest, 0.95)
    else:
        highest = np.zeros(len(samples))
        critical = np.nan
    p = (1.0 + np.sum(highest[:, None] >= point / std, axis=0)) / (1 + len(samples))
    sep = (1.0 + np.sum(residual >= point / std, axis=0)) / (1 + len(samples))
    low, high = np.quantile(samples, [0.025, 0.975], axis=0)
    return pd.DataFrame(
        dict(
            n_days=n,
            family_size=k,
            testable=int(valid.sum()),
            block=block,
            scale=scale,
            replications=len(samples),
            log_sd=sd,
            estimate=np.expm1(point),
            lower=np.where(valid, np.expm1(low), np.nan),
            upper=np.where(valid, np.expm1(high), np.nan),
            critical95=critical,
            simultaneous_lower=np.expm1(point - critical * std),
            p_individual=np.where(valid, sep, np.nan),
            p_joint=np.where(valid, p, np.nan),
            nonflat_days=(data != 0).sum(axis=0),
        )
    )


def read(key):
    return pd.read_csv(T / (key + ".csv.gz"))


def family(kind):
    if kind == "venue":
        n = 334
        scale = 334
        period = "year"
        daily = read("venue_daily")
        perf = read("venue_performance")
        main = perf[(perf.scenario == "standard") & (perf.period == period)]
        excluded = main.loc[main.status != "closed", KEYS]
        if len(excluded):
            print("unclosed, no inference for", excluded.to_dict("records"), flush=True)
        requested = 126
    else:
        n = 699
        scale = 365
        period = "late"
        keys = [
            coin + addition
            for coin in ("btc", "eth")
            for addition in ([""] if kind == "primary" else ["", "_extra"])
        ]
        if kind == "alts":
            keys = []
        pieces = []
        for key in keys:
            assets = read(key + "_daily")
            assets["asset"] = assets.symbol.str[:3]
            assets["venue"] = "USDT"
            pieces.append(assets)
        if kind in ("extended", "joint"):
            pieces = [x.loc[~x.rule.isin(SLOW)] for x in pieces]
        if kind in ("alts", "joint"):
            pieces.append(read("alts_daily").assign(asset="Alts", venue="USDT"))
        daily = pd.concat(pieces, ignore_index=True)
        if kind == "alts":
            daily = daily.loc[daily.asset == "Alts"]
        requested = dict(primary=42, extended=58, joint=64, alts=6)[kind]
    sample = daily.loc[daily.period == period]
    index = sample.pivot(index="day", columns=KEYS, values="nav")
    entries = sample.groupby(KEYS).entries.sum()
    assert len(index) == n and (np.diff(index.index) == 1).all()
    assert not index.isna().any().any()
    keys = [key for key in index.columns if key[2] not in ("HOLD", "CLOCK")]
    assert len(keys) == requested or (
        kind == "venue"
        and len(keys) == requested - (~excluded.rule.isin(["HOLD", "CLOCK"])).sum()
    )
    if kind == "primary":
        assert {k[2] for k in keys} == SOURCE_DATES.keys()
    if kind == "extended":
        assert {k[2] for k in keys} == set(DATES) | set(SOURCE_DATES)
    returns = pd.DataFrame(logret(index.to_numpy()), columns=index.columns)
    return keys, entries, returns, scale, requested


def analyze(kind):
    keys, entries, returns, scale, requested = family(kind)
    out = []
    references = ["cash"] if kind in ("joint", "alts") else ["cash", "HOLD", "CLOCK"]
    for block in (30, 90):
        w = weights(len(returns), block)
        for ref in references:
            series = []
            meta = []
            for key in keys:
                z = returns[key].to_numpy()
                value = int(entries[key])
                if ref != "cash":
                    other = (key[0], key[1], ref)
                    if other not in entries.index:
                        continue
                    z = z - returns[other].to_numpy()
                series.append(z)
                meta.append(
                    dict(
                        family=kind,
                        benchmark=ref,
                        requested=requested,
                        **dict(zip(KEYS, key)),
                        trades=value,
                        sparse=value < 30,
                    )
                )
            result = inference(np.column_stack(series), scale, block, w)
            report = pd.concat([pd.DataFrame(meta), result], axis=1)
            assert not (report.p_individual > report.p_joint + 1.0e-12).any()
            out.append(report)
            print(
                kind,
                ref,
                block,
                len(report),
                int(report.estimate.gt(0.0).sum()),
                int(report.simultaneous_lower.gt(0.0).sum()),
                flush=True,
            )
    table = pd.concat(out, ignore_index=True)
    csv(table, T / ("uncertainty_" + kind + ".csv"))
    return table


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "family", nargs="+", choices=["primary", "extended", "joint", "venue", "alts"]
    )
    for k in p.parse_args().family:
        analyze(k)
