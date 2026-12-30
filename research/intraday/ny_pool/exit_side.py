"""Re-read active-buyer columns from the original USD-M monthly bars.
This exporter is only necessary for rebuilding directional exit market inputs.
"""

import numpy as np
import pandas as pd

from base import SRC, digest, opens, read, save
from market import build


def load(a):
    from extract import bars, tape

    z, _ = bars.calendar()
    m, _ = tape()
    rows = a.row.to_numpy()
    after = rows + 1
    after = after[after < len(z)]
    after = after[
        (z.id.to_numpy()[after] == z.id.to_numpy()[after - 1])
        & (z.day.to_numpy()[after] == z.day.to_numpy()[after - 1] + 1)
    ]
    subset = z.loc[np.unique(np.r_[rows, after])]
    buy = np.full((len(z), 1440, 2), np.nan)
    meta = []
    for j, ((s, month), g) in enumerate(subset.groupby(["pair", "month"])):
        path, link = bars.location("m1", month, s)
        rows = g.index.to_numpy()
        if path.exists():
            sha = digest(path)
            check = path.with_suffix(".CHECKSUM")
            if check.exists():
                assert check.read_text().split()[0] == sha
        else:
            sha = ""
        data, _ = bars.raw_bars("m1", s, month)
        day = data[g.date.dt.day.to_numpy() - 1]
        ok = np.isclose(
            day[:, :, 4], m[rows, :, 3], rtol=1.0e-9, atol=1.0e-7
        ) & np.isclose(
            day[:, :, 5], m[rows, :, 1] * m[rows, :, 3], rtol=1.0e-9, atol=1.0e-6
        )
        buy[rows] = np.where(ok[:, :, None], day[:, :, 7:9], np.nan)
        issue = (~ok) & (m[rows, :, 3] > 0)
        if issue.any():
            for ix in np.flatnonzero(issue.any(1)):
                date = str(g.date.iloc[ix].date())
                local, lnk = bars.location("m1", date, s)
                if not local.exists():
                    continue
                replacement = bars.raw_bars("m1", s, date)[0][0]
                r = rows[ix]
                keep = (
                    issue[ix]
                    & np.isclose(
                        replacement[:, 4], m[r, :, 3], rtol=1.0e-9, atol=1.0e-7
                    )
                    & np.isclose(
                        replacement[:, 5],
                        m[r, :, 1] * m[r, :, 3],
                        rtol=1.0e-9,
                        atol=1.0e-6,
                    )
                )
                buy[r, keep] = replacement[keep, 7:9]
                meta.append(
                    dict(
                        symbol=s,
                        tag=date,
                        sha256=digest(local),
                        coverage=int(keep.sum()),
                        missing=0,
                        url=lnk,
                    )
                )
        missing = (~np.isfinite(buy[rows, :, 0])) & (m[rows, :, 3] > 0)
        meta.append(
            dict(
                symbol=s,
                tag=month,
                sha256=sha,
                coverage=int(ok.sum()),
                missing=int(missing.sum()),
                url=link,
            )
        )
        if (j + 1) % 200 == 0:
            print("archives", j + 1, flush=True)
    save(pd.DataFrame(meta), SRC / "active_side.csv.gz")
    print("unconfirmed all calendar", sum(v["missing"] for v in meta), flush=True)
    return buy


if __name__ == "__main__":
    a = opens().loc[read("expanded", SRC).oid]
    build(a, "direction_market", buy=load(a))
