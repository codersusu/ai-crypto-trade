"""Price changes in the input separately from changes in execution latency."""

import numpy as np
import pandas as pd
from premium_grid import RANKS, read
from premium_minutes import classify, MISSING
from rank_days import Account, N, PERIODS, CASES, signal
from legacy import new_floors, measure, reconstruct
from market import csv
from public_data import T
from panel import panel
from notices import eligible

NAMES = ("reference", "aligned", "last_early", "all_early")
SUB = ("whole", "late")


def slice_minutes(values, ids, early):
    """The first prediction of the day reads the previous day's final minutes."""
    idx = np.arange(96)[:, None] * 15 - np.array([11, 6, 1])[None, :] - early
    vals = np.empty((len(ids), 96, 3))
    for j, d in enumerate(ids):
        vals[j, 0] = values[d - 1][idx[0]]
        vals[j, 1:] = values[d][idx[1:]]
    return vals


def arrange(x):
    return (
        classify(x.reshape(-1, 3))
        .reshape(N, 3, 96)
        .transpose(0, 2, 1)
        .reshape(N * 96, 3)
    )


def inputs(a, store):
    rows = a.ranks[:, RANKS - 1].ravel()
    ix = np.arange(96)[:, None] * 3 - np.array([3, 2, 1])[None, :]
    old = panel("premium").ravel()[rows[:, None, None] * 288 + ix]
    feeds = {"reference": arrange(old)}
    for name, e in zip(NAMES[1:], ([0, 0, 0], [0, 0, 1], [1, 1, 1])):
        feeds[name] = arrange(slice_minutes(store, rows, np.array(e)))
    allowed = eligible(np.ones((N * 96, 36), dtype="i1"), 240)[:, RANKS - 1].astype(
        bool
    )
    reference = np.where(
        allowed & (feeds["reference"] != MISSING), feeds["reference"], 0
    )
    assert np.array_equal(reference, signal("BASIS")[:, RANKS - 1])
    assert np.count_nonzero(reference) == 9146
    return allowed, feeds


def classify_changes(allowed, feeds):
    old = feeds["reference"]
    total = np.logical_and.reduce([v != MISSING for v in feeds.values()])
    p, j = np.nonzero(~allowed | np.logical_or.reduce([v != 0 for v in feeds.values()]))
    audit = pd.DataFrame(
        dict(
            day=p // 96,
            slot=p % 96,
            rank=RANKS[j],
            eligible=allowed[p, j].astype(int),
            **{k: v[p, j] for k, v in feeds.items()},
        )
    )
    summary = []
    for span in SUB:
        start, stop = PERIODS[span]
        window = slice(start * 96, stop * 96)
        ok = allowed[window]
        a = old[window]
        for name, f in feeds.items():
            b = f[window]
            common = ok & (a != MISSING) & (b != MISSING)
            summary.append(
                dict(
                    period=span,
                    scenario=name,
                    points=a.size,
                    eligible=ok.sum(),
                    overlap=common.sum(),
                    shared=(ok & total[window]).sum(),
                    reference_unknown=(ok & (a == MISSING)).sum(),
                    unknown=(ok & (b == MISSING)).sum(),
                    reference=((abs(a) == 1) & ok).sum(),
                    triggers=((abs(b) == 1) & ok).sum(),
                    retained=((a == b) & (a != 0) & common).sum(),
                    switched=((a == -b) & (a != 0) & common).sum(),
                    missed=((a != 0) & (b == 0) & common).sum(),
                    added=((a == 0) & (b != 0) & common).sum(),
                    unpaired_ref=((abs(a) == 1) & (b == MISSING) & ok).sum(),
                    unpaired_new=((a == MISSING) & (abs(b) == 1) & ok).sum(),
                    common_triggers=((abs(b) == 1) & ok & total[window]).sum(),
                )
            )
    return total, audit, pd.DataFrame(summary)


def simulate(a, inputs, available, complete):
    full, orders, days = [], [], []
    case = CASES["standard"]
    for coverage in ("own", "common"):
        for name, v in inputs.items():
            active = (v != MISSING) & available
            if coverage == "common":
                active &= complete
            s = np.zeros((N * 96, 36), dtype="i1")
            s[:, RANKS - 1] = np.where(active, v, 0)
            for span in SUB:
                start, end = PERIODS[span]
                meta = dict(coverage=coverage, period=span, scenario=name)
                d, log = a.run(s, 240, start, end, case, log=True)
                f, check = reconstruct(a, s, 240, start, end, case, d, log)
                st = measure(d)
                st.update(
                    nav_diff=check["nav_diff"],
                    stress_diff=check["stress_diff"],
                    intended=np.count_nonzero(s[start * 96 : end * 96]),
                    outside_top5=f.net.sum() - f.net.nlargest(5).sum(),
                    outside_top1=f.net.sum() - f.net.nlargest(1).sum(),
                )
                full.append(meta | st)
                days.append(
                    d[["nav", "stress_dd", "opened"]]
                    .rename(columns={"stress_dd": "stress", "opened": "entries"})
                    .assign(day=np.arange(start, end), **meta)
                )
                orders.append(
                    f[["symbol", "start", "end", "net", "net_bp"]].assign(**meta)
                )
    return pd.DataFrame(full), pd.concat(days), pd.concat(orders)


def main():
    a = Account()
    a.rules[:, 1] = new_floors(a.z)
    allowed, feeds = inputs(a, read())
    complete, audit, counts = classify_changes(allowed, feeds)
    print(counts.to_string(index=False), flush=True)
    full, days, orders = simulate(a, feeds, allowed, complete)
    print(
        full[
            [
                "coverage",
                "period",
                "scenario",
                "intended",
                "entries",
                "final",
                "stress_dd",
                "outside_top5",
            ]
        ].to_string(index=False),
        flush=True,
    )
    for name, x in (
        ("exceptions", audit),
        ("counts", counts),
        ("performance", full),
        ("daily", days),
        ("orders", orders),
    ):
        csv(x, T / ("premium_grid_" + name + (".csv" if len(x) < 1000 else ".csv.gz")))


if __name__ == "__main__":
    main()
