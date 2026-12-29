"""Audit missing observations on the precommitted 2-second local time grid.

Only receipt ages and scheduler delays are released, never five-level messages.
"""

import numpy as np
import pandas as pd

from comparison import live
from pulse import START, END, SYMS
from public_data import T
from market import csv


def run():
    data, grid, unit = live(END)
    assert np.array_equal(grid, np.arange(START, END, 2000))
    s = data.pivot(index="sample", columns="s", values="recv").reindex(
        index=grid, columns=SYMS
    )
    delays = data.groupby("sample").lag
    assert (delays.nunique() == 1).all()
    lag = delays.max().reindex(grid)
    age = s.rsub(grid, axis=0)
    assert np.nanmin(age.to_numpy()) >= 0 and lag.max() <= 500
    frame = age.assign(sampling_ms=lag).reset_index()
    frame.columns = ["sample", *SYMS, "sampling_ms"]
    csv(frame, T / "pulse_ages.csv.gz")
    n = age.count(axis=1).to_numpy()
    print("market count", pd.Series(n).value_counts().to_dict(), flush=True)
    mask = n == 0
    runs = np.diff(np.r_[0, mask.astype(int), 0])
    sizes = np.flatnonzero(runs == -1) - np.flatnonzero(runs == 1)
    print(
        "absent",
        int(mask.sum()),
        "runs",
        len(sizes),
        "max",
        sizes.max(initial=0),
        flush=True,
    )
    print(
        "partial",
        frame[(n > 0) & (n < len(SYMS))].head().to_string(index=False),
        flush=True,
    )
    summary = []
    for j in np.unique(unit):
        ids = np.where(unit == j)[0]
        part = age.iloc[ids]
        complete = n[ids] == len(SYMS)
        summary.append(
            dict(
                unit=j,
                begin=grid[ids[0]],
                total=len(ids),
                absent=int((n[ids] == 0).sum()),
                complete=int(complete.sum()),
                incomplete=int(((n[ids] > 0) & ~complete).sum()),
                fresh_1s=(part <= 1000).all(axis=1).sum(),
                fresh_5s=(part <= 5000).all(axis=1).sum(),
                median_lag=lag.iloc[ids].median(),
                p95_lag=lag.iloc[ids].quantile(0.95),
            )
        )
    csv(pd.DataFrame(summary), T / "pulse_coverage.csv")


if __name__ == "__main__":
    run()
