"""Parse the unsorted metrics feed literally; discard conflicting snapshots."""

import math
import argparse
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd

from archive import CACHE, SOURCE, location, retrieve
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
        if (
            len(t) != 19
            or t[:10] != day
            or s != sym
            or t[10:11] != b" "
            or t[13:14] != b":"
            or t[16:] != b":00"
            or not t[11:13].isdigit()
            or not t[14:16].isdigit()
        ):
            badtime += 1
            continue
        hour, minute = int(t[11:13]), int(t[14:16])
        if hour >= 24 or minute >= 60 or minute % 5:
            badtime += 1
            continue
        n = hour * 60 + minute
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


def scope():
    # The first two decisions for a new entrant may need an observation
    # from its previous UTC day. Availability of that day is never an admission rule.
    z, r = calendar()
    use = z["rank"] > 0
    use.loc[r.ravel() - 1] = True
    return z[(z.date >= "2021-12-01") & use]


def warmup():
    view = scope()
    jobs = [
        ("oi", (r.date.strftime("%Y-%m-%d"), r.pair), True)
        for r in view[view["rank"] < 0].itertuples()
    ]
    with ThreadPoolExecutor(3) as pool:
        rows = list(pool.map(retrieve, jobs))
    df = pd.DataFrame(
        rows,
        columns=["kind", "period", "symbol", "status", "bytes", "sha256", "verified"],
    )
    df.to_csv(SOURCE / "oi_warmup.csv", index=False)
    print(df.status.value_counts())


def build_oi():
    a = panel("oi", "w+")
    a[:] = np.nan
    rows = []
    for i, r in enumerate(scope().itertuples()):
        d = r.date.strftime("%Y-%m-%d")
        path, _ = location("oi", d, r.pair)
        raw = csvzip(path) if path.exists() else b""
        x, stat = parse(raw, d, r.pair)
        a[r.Index] = x
        rows.append(
            dict(
                date=d,
                asset=r.symbol,
                eligible=r.rank > 0,
                missing=int(not raw),
                **stat,
            )
        )
        if (i + 1) % 10000 == 0:
            print("oi", i + 1, flush=True)
    a.flush()
    info = pd.DataFrame(rows)
    info.to_csv(CACHE / "quality_oi.csv", index=False)
    print(info.sum(numeric_only=True).to_dict(), flush=True)
    return info


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--warmup", action="store_true")
    if p.parse_args().warmup:
        warmup()
    else:
        build_oi()
