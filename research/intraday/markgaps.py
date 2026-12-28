"""Recompose missing five-minute marks from complete archived one-minute OHLC only."""

from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from panel import calendar, raw_bars, panel
from archive import SOURCE, TABLE, retrieve


def recover():
    z, _ = calendar()
    a = panel("mark", "r+")
    cases = pd.read_csv(TABLE / "repair_mark.csv", parse_dates=["day"])
    rows = z.reset_index(names="row").merge(
        cases[cases.unresolved > 0],
        left_on=["date", "symbol"],
        right_on=["day", "asset"],
    )
    jobs = [
        ("mark1", (r.date.strftime("%Y-%m-%d"), r.pair), True)
        for r in rows.itertuples()
    ]
    with ThreadPoolExecutor(4) as pool:
        result = list(pool.map(retrieve, jobs))
    pd.DataFrame(
        result,
        columns=["kind", "period", "symbol", "status", "bytes", "sha256", "verified"],
    ).to_csv(SOURCE / "patch_mark1.csv", index=False)
    audit = []
    for r, rec in zip(rows.itertuples(), result):
        day = rec[1]
        m, _ = raw_bars("mark1", r.pair, day)
        g = m.reshape(288, 5, 9)
        v = np.column_stack(
            [g[:, 0, 0], g[:, :, 1].max(1), g[:, :, 2].min(1), g[:, 4, 3]]
        )
        holes = ~np.isfinite(a[r.row, :, 0])
        ok = holes & np.isfinite(g[:, :, 0]).all(1)
        a[r.row, ok] = v[ok]
        remaining = np.flatnonzero(~np.isfinite(a[r.row, :, 0]))
        audit.append(
            dict(
                day=day,
                symbol=r.symbol,
                eligible=r.eligible,
                before=r.unresolved,
                fixed=r.unresolved - len(remaining),
                missing=len(remaining),
                missing_utc=" ".join(
                    f"{i // 12:02d}:{(i % 12) * 5:02d}" for i in remaining
                ),
            )
        )
    a.flush()
    report = pd.DataFrame(audit)
    report.to_csv(TABLE / "mark_gaps.csv", index=False)
    print(report.groupby(["day", "eligible"])[["before", "fixed", "missing"]].sum())


if __name__ == "__main__":
    recover()
