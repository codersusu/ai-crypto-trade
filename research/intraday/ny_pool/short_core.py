"""Same short window for B2 and the fixed fallback accounts, no annualization."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import numpy as np
import pandas as pd

import agg
from account import CASES, Book
from base import CAL, HOURS, OUT, SRC, TEMP, read, save
from increment import choices
from later import scheduled
from paired import CORE, MODES
from same_side import daily_path, inputs


def fetch(x, p):
    ids = np.unique(p.B2)
    extra = np.setdiff1d(ids[ids >= 0], read("short_tape", SRC).oid)
    sample = x.loc[extra, ["oid", "symbol", "date", "day", "t", "ret"]].copy()
    sample["day"] += len(CAL)
    save(sample, SRC / "short_core.csv")
    agg.CACHE = TEMP / "dec_agg"
    agg.CACHE.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        rows = list(pool.map(agg.collect, sample.itertuples()))
    assert not any(a["error"] for a in rows), [a["error"] for a in rows]
    agg.pack(rows, "short_core")


def replay(export):
    x = read("later_opens", SRC)
    feat, p = scheduled(x)
    extra = choices(Book(override=(x, feat, p, SRC / "later.npz")), x)
    for k in CORE[1:]:
        p[k] = extra[k]
    if export:
        fetch(x, p)
    raw = {**inputs("short_tape"), **inputs("short_core")}
    totals = []
    details = []
    for mode in MODES:
        f = SRC / ("later_direction.npz" if mode == "direction" else "later.npz")
        b = Book(override=(x, feat, p, f))
        for rule in CORE:
            ids = b.effective[rule]
            for h in HOURS:
                for key in ["base", "c16"]:
                    for lag in (500, 5000):
                        case = replace(
                            CASES[key], share=0.001 if mode == "tape" else 0.01
                        )
                        path, _ = daily_path(b, ids, h, case, raw, lag)
                        who = ids[: len(path)]
                        summary = b.summary(who, path, (0, 27))
                        summary.pop("cagr")
                        tag = dict(mode=mode, rule=rule, hours=h, case=key, lag=lag)
                        totals.append(dict(**tag, **summary))
                        log = b.ledger(who, path)
                        details.append(
                            log[
                                "date symbol oid status before qty entry exit net funding after wait".split()
                            ].assign(**tag)
                        )
    save(pd.DataFrame(totals), OUT / "short_core.csv")
    save(pd.concat(details, ignore_index=True), OUT / "short_core_ledger.csv.gz")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--fetch", action="store_true")
    replay(p.parse_args().fetch)
