"""Replace only the three known conflicted days by transaction aggregates in a sensitivity.

The baseline keeps valid minute bars; here even the sparser 2025-10-10
prints are used without choosing the more profitable file. Eligibility stays fixed.
"""

from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from archive import CACHE, TABLE
from external import manifest
from panel import calendar, raw_bars
from tapes import daily
from repair import from_prints

DAYS = ["2024-10-28", "2025-01-14", "2025-10-10"]


def process(item):
    r, sym, d = item
    log = []
    p = daily(sym, d, "trades", log)
    file = CACHE / "alt" / f"{sym}_{d}.npy"
    if file.exists():
        x = np.load(file)
    else:
        x = from_prints(p, d)
        np.save(file, x)
    old = raw_bars("m1", sym, d[:7])[0][int(d[-2:]) - 1]
    obs = x[:, [6, 4, 5, 8]]
    prev = old[:, [6, 4, 5, 8]]
    mismatch = ~np.isclose(
        np.nan_to_num(obs), np.nan_to_num(prev), rtol=1e-7, atol=1.0e-5
    ).all(1)
    stat = dict(
        day=d,
        pair=sym,
        row=r,
        tape=int(np.nansum(x[:, 6])),
        original=int(np.nansum(old[:, 6])),
        tape_quote=np.nansum(x[:, 5]),
        original_quote=np.nansum(old[:, 5]),
        conflicts=int(mismatch.sum()),
        revived=int(((x[:, 6] > 0) & ~(old[:, 6] > 0)).sum()),
        vanishing=int((~(x[:, 6] > 0) & (old[:, 6] > 0)).sum()),
    )
    return stat, log[0]


def fetch():
    z, _ = calendar()
    (CACHE / "alt").mkdir(exist_ok=True)
    view = z[z.date.isin(pd.to_datetime(DAYS)) & (z["rank"] > 0)]
    work = [
        (r.Index, r.pair, r.date.strftime("%Y-%m-%d"))
        for r in view.sort_values(["date", "rank"]).itertuples()
    ]
    stats = []
    sources = []
    assert len(work) == 108
    with ThreadPoolExecutor(2) as pool:
        for i, (stat, m) in enumerate(pool.map(process, work)):
            stats.append(stat)
            sources.append(m)
            if (i + 1) % 10 == 0:
                print("prints", i + 1, flush=True)
    manifest("disputes", sources)
    a = pd.DataFrame(stats)
    a.to_csv(TABLE / "disputes.csv", index=False, float_format="%.11g")
    print(
        a.groupby("day")[
            ["tape", "original", "conflicts", "revived", "vanishing"]
        ].sum()
    )


if __name__ == "__main__":
    fetch()
