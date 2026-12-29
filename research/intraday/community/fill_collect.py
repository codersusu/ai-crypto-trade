"""Chronological public-fill reduction. Save anonymous joins only in ignored cache."""

from __future__ import annotations

import argparse
from datetime import date
import gc
import hashlib
import json
from pathlib import Path
import tempfile
import time
import numpy as np
import pandas as pd
import pyarrow as pa

from public_fills import (
    OUT,
    COINS,
    MONTHS,
    END,
    records,
    retrieve,
    funding,
    FUND,
    epoch_ms,
    cal,
)
from public_data import ROOT, T, sha
from market import csv
from fill_math import read, extract, aggregate, votes
from fill_cohorts import status, advance, month_table

DAILY = OUT / "stats"
SCORES = OUT / "months"


def tag():
    return " ".join(sha(ROOT / f) for f in ("fill_math.py", "fill_cohorts.py"))


def next_month(d):
    return date(d.year, d.month + 1, 1)


def monthly_rates(end):
    if not FUND.exists():
        if not (OUT / f"ctx_{end}.json").exists():
            raise ValueError(f"context not complete through {end}")
        return funding(end)
    return pd.read_csv(FUND)


def fees(rate, c, d, stop):
    r = rate[rate.asset.eq(c)]
    x = r[r.ms.ge(epoch_ms(d)) & r.ms.lt(epoch_ms(stop))].copy()
    assert len(x) == (stop - d).days * 24 and (x.ms.diff().dropna() > 0).all()
    return x


def source_check(r):
    # Compare exact millisecond stamps plus non-amplified decimal source fields.
    return hashlib.sha256(
        r[["ms", "rate", "oracle"]].to_csv(index=False, float_format="%.11g").encode()
    ).hexdigest()


def vote_check(s):
    if s.empty:
        return "empty"
    x = pd.util.hash_pandas_object(s[["key", "balance", "top", "bottom"]], index=False)
    return hashlib.sha256(np.sort(x.to_numpy()).tobytes()).hexdigest()


def episode_day(item, day, leaders, rate):
    folder = DAILY / str(day)
    folder.mkdir(exist_ok=True, parents=True)
    check = folder / "read.json"
    files = [
        folder / f"{c}_{name}.parquet" for c in COINS for name in ("edge", "summary")
    ]
    files.append(folder / "minutes.npz")
    api = dict(
        digest=item.sha256,
        code=tag(),
        priors={c: vote_check(leaders[c]) for c in COINS},
        rate={c: source_check(rate[c]) for c in COINS},
    )
    if check.exists():
        rec = json.loads(check.read_text())
        assert rec["inputs"] == api, f"revision at {day}"
        assert [sha(f) for f in files] == rec["artifacts"]
        for c in COINS:
            z = pd.read_parquet(
                folder / f"{c}_summary.parquet", columns=["key", "change"]
            )
            advance(leaders[c], z)
        return rec["stats"], False
    days = []
    pulse = {}
    with tempfile.TemporaryDirectory(dir=OUT) as tmp:
        path = Path(tmp) / "source"
        retrieve(item, path)
        t, total = read(path)
        for c in COINS:
            x = extract(t, c, day)
            a, b, info = aggregate(x, rate[c])
            pulse[c] = votes(x, leaders[c], day)
            advance(leaders[c], a)
            days.append(dict(asset=c, day=str(day), all_rows=total, **info))
            a.to_parquet(
                folder / f"{c}_summary.parquet", index=False, compression="zstd"
            )
            b.to_parquet(folder / f"{c}_edge.parquet", index=False, compression="zstd")
            del x, a, b
        np.savez_compressed(folder / "minutes.npz", **pulse)
        del t
        gc.collect()
        pa.default_memory_pool().release_unused()
    meta = dict(inputs=api, artifacts=[sha(f) for f in files], stats=days)
    check.write_text(json.dumps(meta, default=lambda x: x.item()))
    return days, True


def read_month(c, d):
    f = SCORES / f"{c}_{d}.parquet"
    return pd.read_parquet(f)


def rebuild(c, d, end, rate, prices):
    want = prices[prices.asset.eq(c)].sort_values("ms")
    base = rate.iloc[0].mark
    end_px = want[want.ms.ge(epoch_ms(end))].iloc[0].mark
    paths = [DAILY / str(day) for day in cal(d, end)]
    with np.load(OUT / f"equity_{d}.npz") as f:
        equity = pd.Series(f["equity"], index=f["key"])
    days = [pd.read_parquet(p / f"{c}_summary.parquet") for p in paths]
    edge = [pd.read_parquet(p / f"{c}_edge.parquet") for p in paths]
    z = month_table(days, edge, rate, base, end_px, equity)
    dest = SCORES / f"{c}_{d}.parquet"
    z.to_parquet(dest, index=False, compression="zstd")
    print(
        "verified",
        c,
        d,
        "pairs",
        len(z),
        "continuous",
        int(z.continuous.sum()),
        "selection",
        int(z.primary.sum()),
        "joins",
        int(z.joined.sum()),
        flush=True,
    )
    return z


def run(stop=END):
    assert MONTHS[0] < stop <= END
    DAILY.mkdir(exist_ok=True, parents=True)
    SCORES.mkdir(exist_ok=True, parents=True)
    manifest = records()
    lines = []
    previous = {c: None for c in COINS}
    for d in MONTHS:
        if d >= stop:
            break
        end = next_month(d)
        prices = monthly_rates(end)
        rate = {c: fees(prices, c, d, end) for c in COINS}
        keep = {c: status(previous[c]) for c in COINS}
        previous.clear()
        for day in cal(d, min(end, stop)):
            now = time.monotonic()
            data, new = episode_day(manifest["fills", day], day, keep, rate)
            lines.extend(data)
            if new:
                print(
                    "fills",
                    day,
                    data[0]["all_rows"],
                    sum(v["rows"] for v in data),
                    sum(v["broken"] for v in data),
                    round(time.monotonic() - now, 1),
                    flush=True,
                )
        if end > stop:
            break
        for c in COINS:
            previous[c] = rebuild(c, d, end, rate[c], prices)
        gc.collect()
        pa.default_memory_pool().release_unused()
    if stop == END:
        df = pd.DataFrame(lines)
        assert len(df) == 2 * (END - MONTHS[0]).days
        csv(df, T / "public_history.csv.gz")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stop", type=date.fromisoformat, default=END)
    run(p.parse_args().stop)
