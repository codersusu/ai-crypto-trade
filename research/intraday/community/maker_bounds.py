"""Paired order diagnostics conditional on executable quotations.

The unobserved subset often has no executable alternative. Break-even
arithmetic is a sensitivity measure, not a way to assign these orders PnL.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from market import csv
from public_data import T
from uncertainty import weights

METRICS = {
    "rejection": ("rejected", "eligible"),
    "completed": ("complete", "eligible"),
    "conditional_fill": ("filled", "posted"),
    "priced": ("paired", "eligible"),
    "after": ("mark_after_sum", "mark_after_n"),
    "saved": ("saved_sum", "saved_n"),
    "incomplete": ("saved_miss_sum", "saved_miss_n"),
    "missed_move": ("move_miss_sum", "move_miss_n"),
}
TAG = ["group", "model", "amount", "depth"]


def measure(x, w):
    out = {}
    for name, (u, v) in METRICS.items():
        z = x[[u, v]].to_numpy(dtype=float)
        one = w @ z
        assert z[:, 1].sum() > 0 and (one[:, 1] > 0).all()
        dist = one[:, 0] / one[:, 1]
        point = z[:, 0].sum() / z[:, 1].sum()
        a, b = np.quantile(dist, [0.025, 0.975])
        out.update({name: point, name + "_lo": a, name + "_hi": b})
    assert np.array_equal(x.paired, x.saved_n)
    missing = x.eligible.sum() - x.paired.sum()
    return dict(
        **out,
        eligible=x.eligible.sum(),
        paired=x.paired.sum(),
        missing=missing,
        break_even_missing=-x.saved_sum.sum() / missing if missing else np.nan,
        months=len(x),
        positive_months=int((x.saved_sum > 0).sum()),
        nonempty_months=int((x.saved_n > 0).sum()),
    )


def main():
    frame = pd.read_csv(T / "maker_days.csv.gz")
    assert len(frame) == 2840
    ref = pd.read_csv(T / "maker.csv").set_index(TAG, verify_integrity=True)
    records = []
    common = pd.date_range("2021-01-01", periods=71, freq="MS")
    w = weights(len(common), 3)
    for k, data in frame.groupby(TAG):
        x = data.sort_values("day")
        assert pd.DatetimeIndex(x.day).equals(common)
        z = measure(x, w)
        for key, source in (
            ("saved", "saved_bp"),
            ("completed", "complete_rate"),
            ("after", "mark_after_bp"),
        ):
            np.testing.assert_allclose(
                z[key], ref.loc[k, source], atol=1.0e-9, rtol=0.0
            )
        records.append(dict(**dict(zip(TAG, k)), **z))
    csv(pd.DataFrame(records), T / "maker_bounds.csv")


if __name__ == "__main__":
    main()
