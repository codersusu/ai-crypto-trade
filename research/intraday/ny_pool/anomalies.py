"""Second-source checks for aggregate archive gaps and invalid quantities."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from account import Book
from base import HOURS, OUT, PERIODS, SRC, opens, read, save
from breakdown import result


def jobs(a):
    from holes import file

    observed, meta = file(
        a, "trades", a.t + np.r_[np.arange(-35, 7), 240:247, 420:427, 480:487]
    )
    study = dict(**meta, symbol=a.symbol, date=a.date)
    s = observed.get(a.t - 31, {}).get("c", np.nan)
    e = observed.get(a.t - 1, {}).get("c", np.nan)
    rec = dict(
        oid=a.oid,
        symbol=a.symbol,
        date=a.date,
        bars=sum(j in observed for j in range(a.t - 35, a.t)),
        start=s,
        end=e,
        ret=e / s - 1,
        kline=a.ret,
    )
    for h in (0, *HOURS):
        z = observed.get(a.t + h * 60 + 1)
        if z:
            rec[f"qty{h}"] = z["v"]
            rec[f"vwap{h}"] = z["q"] / z["v"]
    return study, rec


def main():
    issues = read("expanded_archives", SRC)
    idx = issues[
        (issues.gaps > 0)
        | (issues.invalid > 0)
        | (issues.bars < 35)
        | (issues.delta_bp.abs() > 1.0e-8)
    ].oid
    inputs = opens().iloc[idx]
    with ThreadPoolExecutor(max_workers=2) as pool:
        out = list(pool.map(jobs, inputs.itertuples()))
    save(pd.DataFrame([p[0] for p in out]), SRC / "exceptions.csv")
    raw = pd.DataFrame([p[1] for p in out])
    save(raw, OUT / "crosscheck.csv")
    print(
        raw[["symbol", "date", "bars", "ret", "kline"]].to_string(index=False),
        flush=True,
    )


def checks():
    b = Book()
    x = read("crosscheck")
    a = read("expanded_archives", SRC)
    rows = []
    for rule in ["B36", "U36"]:
        for period in PERIODS:
            ids = b.select(rule, period)
            for h in HOURS:
                for kind, bad in [
                    ("flagged", x.oid),
                    ("incomplete", a.oid[a.bars < 35]),
                ]:
                    keep = ids[~np.isin(ids, bad)]
                    rows.append(
                        dict(
                            rule=rule,
                            hours=h,
                            period=period,
                            skip=kind,
                            dropped=len(ids) - len(keep),
                            **result(b, keep, h, period),
                        )
                    )
    save(pd.DataFrame(rows), OUT / "crosscheck_skips.csv")


if __name__ == "__main__":
    import sys

    if "--fetch" in sys.argv:
        main()
    checks()
