"""Parse the unsorted metrics feed literally; discard conflicting snapshots."""

import math
import numpy as np
import pandas as pd

from archive import CACHE, location
from panel import calendar, panel, csvzip


def parse(data, date, symbol):
    out = np.full(288, np.nan)
    day = date.encode()
    sym = symbol.encode()
    last = -1
    invalid = badtime = 0
    seen = {}
    duplicates = 0
    disordered = 0
    conflict = set()
    for line in data.splitlines():
        if line.startswith(b"create_time"):
            continue
        fields = line.split(b",", 3)
        if len(fields) != 4:
            invalid += 1
            continue
        t, s, v = fields[:3]
        if len(t) < 19 or t[:10] != day or s != sym or t[16:] != b":00":
            badtime += 1
            continue
        n = int(t[11:13]) * 60 + int(t[14:16])
        if n >= 1440 or n % 5:
            badtime += 1
            continue
        i = n // 5
        disordered += int(i < last)
        last = i
        try:
            q = float(v.strip(b'"'))
        except ValueError:
            q = float("nan")
        if not math.isfinite(q) or q <= 0:
            q = None
            invalid += 1
        if i in seen:
            duplicates += 1
            if seen[i] != q:
                conflict.add(i)
        seen[i] = q
    for i, q in seen.items():
        if q is not None and i not in conflict:
            out[i] = q
    return out, dict(
        records=len(seen) + duplicates,
        disordered=disordered,
        badtime=badtime,
        invalid=invalid,
        duplicates=duplicates,
        conflicts=len(conflict),
        usable=int(np.isfinite(out).sum()),
    )


def build_oi():
    z, _ = calendar()
    a = panel("oi", "w+")
    a[:] = np.nan
    rows = []
    for i, r in enumerate(z[(z.date >= "2021-12-01") & (z["rank"] > 0)].itertuples()):
        d = r.date.strftime("%Y-%m-%d")
        path, _ = location("oi", d, r.pair)
        raw = csvzip(path) if path.exists() else b""
        x, stat = parse(raw, d, r.pair)
        a[r.Index] = x
        rows.append(dict(date=d, asset=r.symbol, missing=int(not raw), **stat))
        if (i + 1) % 10000 == 0:
            print("oi", i + 1, flush=True)
    a.flush()
    info = pd.DataFrame(rows)
    info.to_csv(CACHE / "quality_oi.csv", index=False)
    print(info.sum(numeric_only=True).to_dict(), flush=True)
    return info


if __name__ == "__main__":
    build_oi()
