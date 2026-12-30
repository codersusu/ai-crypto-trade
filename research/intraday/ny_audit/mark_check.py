"""Risk estimates for non-core, shifted-clock grids with missing marks."""

import json
import numpy as np
import pandas as pd
from common import MAJORS, SRC, CACHE, cache_bytes, csv, get, digest
from sim import MARK_OFFSET, when
from vision import API


def complete(m):
    records = []
    for s in MAJORS:
        a = m.mark[s]
        slots = np.flatnonzero(~np.isfinite(a["c"]))
        if not len(slots):
            continue
        for k in a:
            a[k] = a[k].copy()
        for d in np.unique(slots // 1440):
            ix = slots[slots // 1440 == d]
            t = when(MARK_OFFSET + ix[0])
            end = when(MARK_OFFSET + ix[-1] + 1)
            day = str(pd.Timestamp(t, unit="ms", tz="UTC").date())
            url = f"{API}markPriceKlines?symbol={s}USDT&interval=1m&startTime={t}&endTime={end - 1}&limit=1500"
            path = CACHE / f"mark_gap_{s}_{day}.json"
            if not path.exists():
                cache_bytes(path, get(url))
            live = {
                int(w[0]): list(map(float, w[1:5]))
                for w in json.loads(path.read_bytes())
            }
            for i in ix:
                time = when(MARK_OFFSET + i)
                use = "api" if time in live else "print_risk_proxy"
                row = dict(
                    asset=s, date=day, ms=time, url=url, sha256=digest(path), source=use
                )
                for j, k in enumerate("ohlc"):
                    val = (
                        live[time][j] if time in live else m.bars[s][k][i + MARK_OFFSET]
                    )
                    assert np.isfinite(val) and val > 0
                    a[k][i] = val
                    row[k] = val
                records.append(row)
    result = pd.DataFrame(records)
    csv(result, "mark_gaps.csv", SRC)
    print(
        "Non-core risk",
        result.groupby(["asset", "source"]).size().to_dict(),
        flush=True,
    )
    return result
