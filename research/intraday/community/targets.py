"""Economic distance to a net annual target, conditional on observed daily paths.

The compensation is hypothetical and proportional to two-way turnover.
This is not a forecast and does not change order sizes, fill state or timing.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from market import csv
from public_data import T
from uncertainty import inference, logret, weights

KEY = ["symbol", "rule", "budget"]
BLOCKS = (30, 90, 180)


def compound(mult, ratio, extra):
    z = mult + ratio * (np.asarray(extra) / 10000)
    assert np.isfinite(z).all() and (z > 0).all()
    return np.expm1(np.mean(np.log(z), axis=0) * 365)


def needed(mult, ratio, goal):
    assert mult.shape == ratio.shape and mult.ndim == 2
    assert (mult > 0).all() and (ratio >= 0).all() and (ratio.max(axis=0) > 0).all()
    # The lower endpoint remains positive even on the busiest day.
    a = -9999 / (ratio / mult).max(axis=0)
    assert (compound(mult, ratio, a) < goal).all()
    b = np.full(len(a), 100.0)
    while True:
        mask = compound(mult, ratio, b) < goal
        if not mask.any():
            break
        b[mask] *= 2
        assert np.isfinite(b).all() and (b < 1.0e9).all()
    for _ in range(68):
        c = (a + b) / 2
        keep = compound(mult, ratio, c) < goal
        a = np.where(keep, c, a)
        b = np.where(keep, b, c)
    extra = (a + b) / 2
    np.testing.assert_allclose(
        compound(mult, ratio, extra), goal, atol=1.0e-10, rtol=0.0
    )
    return extra


def upper(logs, block, w):
    # If all means of -log returns exceed their lower bounds, then all
    # positive log-return means lie below the negated lower bounds.
    x = inference(-logs, 365, block, w)
    assert (x.testable == logs.shape[1]).all()
    m = logs.mean(axis=0) * 365
    out = np.expm1(m + x.critical95.to_numpy() * x.log_sd.to_numpy())
    np.testing.assert_allclose(
        out, -x.simultaneous_lower / (1 + x.simultaneous_lower), atol=1e-10
    )
    single = np.expm1(np.quantile(w @ logs * 365, 0.95, axis=0))
    return out, single, x


def run():
    frame = pd.read_csv(T / "stake_daily.csv.gz")
    paths = pd.read_csv(T / "stake_performance.csv.gz")
    ref = paths[paths.scenario.eq("standard")].copy()
    output = []
    for p, n in (("whole", 2160), ("late", 699)):
        sub = frame[frame.period.eq(p)]
        z = sub.pivot(index="day", columns=KEY, values="nav")
        v = sub.pivot(index="day", columns=KEY, values="turnover")
        assert z.shape == v.shape == (n, 116) and z.columns.equals(v.columns)
        assert np.array_equal(z.index, np.arange(2160 - n, 2160))
        anchors = ref[ref.period.eq(p)].set_index(KEY).reindex(z.columns)
        np.testing.assert_allclose(
            v.sum().to_numpy(), anchors.turnover, atol=1e-5, rtol=1e-9
        )
        np.testing.assert_allclose(z.iloc[-1].to_numpy(), anchors.final, atol=1.0e-7)
        a = z.to_numpy()
        original = np.vstack([np.full(len(z.columns), 1000.0), a[:-1]])
        ratio = v.to_numpy() / original
        mult = a / original
        r = logret(a)
        np.testing.assert_allclose(np.log(mult), r, atol=1.0e-12)
        rate = compound(mult, ratio, 0.0)
        np.testing.assert_allclose(rate, anchors.cagr, rtol=1.0e-6, atol=1.0e-8)
        beta = {f"need{k}": needed(mult, ratio, k / 100) for k in (0, 50, 100)}
        for b in BLOCKS:
            joint, one, aux = upper(r, b, weights(n, b))
            details = z.columns.to_frame(index=False).assign(
                period=p,
                block=b,
                days=n,
                family=116,
                reps=5000,
                critical95=aux.critical95,
                annual=rate,
                log_sd=aux.log_sd,
                indiv_upper=one,
                joint_upper=joint,
                annual_turnover=ratio.mean(axis=0) * 365,
                **beta,
            )
            output.append(details)
            for k, g in details.groupby("budget"):
                print(
                    p,
                    b,
                    k,
                    round(g.joint_upper.max(), 5),
                    (g.joint_upper >= 0.5).sum(),
                    (g.joint_upper >= 1).sum(),
                    flush=True,
                )
    csv(pd.concat(output, ignore_index=True), T / "target_bounds.csv.gz")


if __name__ == "__main__":
    run()
