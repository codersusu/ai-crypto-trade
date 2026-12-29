"""Post-estimation uncertainty for the USD spot timing observation.

Independent circular daily blocks on opposite sides of the original
2020 endpoint. Conditional returns use resampled numerators and counts,
including zero-trade days in the sampling calendar.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from closing import BEGIN, D0, D1, LATE, CLOCKS, minutes, prices, rules
from close_data import read
from uncertainty import SEED, B
from public_data import T
from market import csv


def samples(frame, block, generator):
    x = frame.to_numpy()
    values = np.concatenate((np.nan_to_num(x, nan=0.0), np.isfinite(x)), axis=1)
    n = len(x)
    a = int(np.ceil(n / block))
    full = np.cumsum(
        np.vstack([np.zeros((1, values.shape[1])), values, values[:block]]), axis=0
    )
    k = generator.integers(0, n, (B, a))
    sums = (full[k[:, :-1] + block] - full[k[:, :-1]]).sum(axis=1)
    sums += full[k[:, -1] + n - block * (a - 1)] - full[k[:, -1]]
    left, right = np.split(sums, 2, axis=1)
    assert (right > 0).all()
    return left / right


def run():
    x = read()
    dt = pd.date_range(BEGIN, D1, inclusive="left")
    z = {}
    for clock in CLOCKS:
        v = minutes(BEGIN, D1, clock)
        p = prices(x, v, 48, 30)
        r = (p["end"] / p["trade"] - 1) * 1e4
        for key, d in rules(p).items():
            z[(clock, key)] = np.where(d != 0, d * r, np.nan)
    f = pd.DataFrame(z, index=dt)
    original = f[f.index < pd.Timestamp(D0)]
    new = f[f.index >= pd.Timestamp(D0)]
    late = new[new.index >= pd.Timestamp(LATE)]
    rows = []
    for block in (30, 90):
        rng = np.random.default_rng(SEED)
        sample0 = samples(original, block, rng)
        sample1 = samples(new, block, rng)
        sample2 = samples(late, block, rng)
        for tag, point, draw in [
            ("original", original.mean(), sample0),
            ("new", new.mean(), sample1),
            ("late", late.mean(), sample2),
            ("decline", original.mean() - new.mean(), sample0 - sample1),
        ]:
            q = np.quantile(draw, [0.025, 0.975], axis=0)
            for i, (clock, key) in enumerate(f.columns):
                rows.append(
                    dict(
                        period=tag,
                        block=block,
                        clock=clock,
                        rule=key,
                        reps=B,
                        gross_bp=point.iloc[i],
                        lower=q[0, i],
                        upper=q[1, i],
                    )
                )
    out = pd.DataFrame(rows)
    check = pd.read_csv(T / "closing_spot.csv")
    a = out.merge(check, on=["period", "clock", "rule"], validate="m:1")
    assert len(a) == 48
    np.testing.assert_allclose(a.gross_bp_x, a.gross_bp_y)
    csv(out, T / "closing_drift.csv")


if __name__ == "__main__":
    run()
