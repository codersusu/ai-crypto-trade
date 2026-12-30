"""Apply the three fixed tape assumptions to the same short extension."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import numpy as np
import pandas as pd

import agg
import later
from account import CASES, Book
from base import CAL, HOURS, OUT, SRC, TEMP, read, save
from same_side import LAGS, daily_path, inputs


def fetch(x, p):
    ids = np.unique(p[["B36", "U36"]].to_numpy())
    z = x.loc[ids[ids >= 0], ["oid", "symbol", "date", "day", "t", "ret"]].copy()
    z["day"] += len(CAL)
    save(z, SRC / "short_tape.csv")
    old = agg.CACHE
    agg.CACHE = TEMP / "dec_agg"
    agg.CACHE.mkdir(parents=True, exist_ok=True)
    try:
        with ThreadPoolExecutor(max_workers=4) as pool:
            rows = list(pool.map(agg.collect, z.itertuples()))
        assert all(not a["error"] for a in rows), [v for v in rows if v["error"]]
        agg.pack(rows, "short_tape")
    finally:
        agg.CACHE = old
    # Active quantity and value of the exit side in the previous daily archive export.
    with np.load(SRC / "later.npz") as data:
        more = dict(data)
    for i, oid in enumerate(more["oid"]):
        a = x.loc[oid]
        m = later.bars(a.symbol, a.day, "1m")
        q = m[:, 7] if a.ret < 0 else m[:, 4] - m[:, 7]
        usd = m[:, 8] if a.ret < 0 else m[:, 5] - m[:, 8]
        assert q.min() >= -1.0e-7 and usd.min() >= -1.0e-5
        vwap = np.divide(usd, q, out=np.zeros_like(q), where=q > 1.0e-9)
        for k, h in enumerate(HOURS, 1):
            j = 900 + h * 60
            ix = more["offsets"][len(more["oid"]) * k + i] + 1
            more["quotes"][ix : ix + 59, 1] = vwap[j + 1 : j + 60]
            more["quotes"][ix : ix + 59, 2] = np.maximum(q[j + 1 : j + 60], 0.0)
    np.savez_compressed(SRC / "later_direction.npz", **more)


def main(export=False):
    x = read("later_opens", SRC)
    feat, p = later.scheduled(x)
    a = p.U36.to_numpy()
    p["U36_range"] = np.where(
        (a >= 0) & (x.ratio.to_numpy()[np.maximum(a, 0)] < 2), a, -1
    )
    if export:
        fetch(x, p)
    tape = inputs("short_tape")
    ledgers = []
    totals = []
    for mode in ["tape", "wide", "direction"]:
        infile = SRC / ("later_direction.npz" if mode == "direction" else "later.npz")
        b = Book(override=(x, feat, p, infile))
        for rule in ["B36", "U36", "U36_range"]:
            ids = b.effective[rule]
            for h in HOURS:
                for key in ["base", "c16"]:
                    for lag in LAGS:
                        case = replace(
                            CASES[key], share=0.001 if mode == "tape" else 0.01
                        )
                        v, extra = daily_path(b, ids, h, case, tape, lag)
                        who = ids[: len(v)]
                        m = b.summary(who, v, (0, 27))
                        m.pop("cagr")
                        m.pop("conflict")
                        tag = dict(mode=mode, rule=rule, hours=h, case=key, lag=lag)
                        totals.append(dict(**tag, **m))
                        ledgers.append(
                            b.ledger(who, v).assign(
                                **tag,
                                in_ms=extra[:, 0],
                                out_ms=extra[:, 1],
                                first_exit_lots=extra[:, 2],
                            )
                        )
    save(pd.DataFrame(totals), OUT / "short_tape.csv")
    save(pd.concat(ledgers, ignore_index=True), OUT / "short_ledger.csv.gz")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--fetch", action="store_true")
    main(p.parse_args().fetch)
