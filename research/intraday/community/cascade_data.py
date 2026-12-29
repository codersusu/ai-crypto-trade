"""Market liquidation event data. No addresses, order IDs or position
records are published. Cache only anonymous minute aggregates.
"""

from __future__ import annotations

import argparse
from datetime import date
import json
from types import SimpleNamespace
import tempfile
from pathlib import Path
import urllib.request

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from public_fills import VERSIONS, retrieve
from public_data import SRC, T, CACHE, ROOT, sha, epoch_ms, D0, D1, monthdays
from market import csv

FIRST = date(2025, 8, 1)
START = (FIRST - D0).days
END = (D1 - D0).days
TEST = (date(2026, 1, 1) - D0).days
SUB = CACHE / "cascade"
PERIODS = {"whole": (START, END), "y25": (START, TEST), "y26": (TEST, END)}
FIELDS = "timestamp dex coin side price size start_position liquidation_method is_liquidation trade_id".split()
MAJORS = ("BTC", "ETH")


def receipts():
    repo, version, _ = VERSIONS["fills"]
    url = f"https://huggingface.co/api/datasets/{repo}/tree/{version}/liquidations?limit=1000"
    with urllib.request.urlopen(url, timeout=60) as f:
        data = {r["path"]: r for r in json.load(f)}
    for month in monthdays(FIRST, D1):
        path = f"liquidations/liquidations_{month}.parquet"
        meta = data[path]
        yield SimpleNamespace(
            period=month,
            url=f"https://huggingface.co/datasets/{repo}/resolve/{version}/{path}",
            bytes=meta["size"],
            sha256=meta["lfs"]["oid"],
        )


def summarise(df, month):
    y = df.loc[df.dex.eq("hyperliquid")].copy()
    assert len(y) > 0
    assert y.liquidation_method.isin(("market", "backstop")).all()
    assert y.side.isin(("buy", "sell")).all() and y.is_liquidation.eq(True).all()
    dt = pd.Period(month, freq="M")
    first = int(dt.start_time.value // 1000000)
    end = int((dt.end_time.value + 1) // 1000000)
    time = (
        pd.to_datetime(y.timestamp, utc=True)
        .astype("datetime64[ms, UTC]")
        .astype("int64")
        .to_numpy()
    )
    assert np.all((first <= time) & (time < end))
    y["minute"] = (time - epoch_ms(D0)) // 60000
    y["day"] = y.minute // 1440
    y["minute"] = y["minute"].astype("int32")
    z = y["size"].astype("float64")
    px = y.price.astype("float64")
    start = y.start_position.astype("float64")
    assert (
        np.isfinite(z).all()
        and np.isfinite(px).all()
        and (z > 0).all()
        and (px > 0).all()
    )
    sell = y.side == "sell"
    close = (sell & (start > 0)) | (~sell & (start < 0))
    y["inconsistent"] = ~close
    y["overfill"] = z > start.abs() + 1e-8
    # Keep a time/venue/coin/trade audit inside temporary processing only.
    y["duplicate"] = y.duplicated(["coin", "timestamp", "trade_id", "side"], keep=False)
    y["market"] = y.liquidation_method.eq("market")
    y["amount"] = px * z
    y["backstop"] = ~y.market
    y["net"] = np.where(sell, y.amount, -y.amount)
    y["row"] = 1
    y["group"] = np.where(y.coin.isin(MAJORS), y.coin, "others")
    index = pd.MultiIndex.from_product(
        [
            range((first - epoch_ms(D0)) // 86400000, (end - epoch_ms(D0)) // 86400000),
            [*MAJORS, "others"],
        ],
        names=["day", "group"],
    )
    stats = y.groupby(["day", "group"])[
        ["row", "market", "backstop", "amount", "duplicate", "inconsistent", "overfill"]
    ].sum()
    stats = stats.reindex(index, fill_value=0).reset_index()
    stats["date"] = pd.to_datetime(stats.day, unit="D", origin=str(D0)).dt.strftime(
        "%Y-%m-%d"
    )
    a = y[y.market]
    aggregates = (
        a.groupby(["coin", "minute"], sort=True, observed=True)
        .agg(cash=("net", "sum"), amount=("amount", "sum"), prints=("row", "sum"))
        .reset_index()
    )
    assert aggregates.prints.sum() == len(a)
    tag = dict(
        raw=len(df),
        native=len(y),
        assets=y.coin.nunique(),
        dates=y.day.nunique(),
        first_ms=int(time.min()),
        last_ms=int(time.max()),
        duplicate=int(y.duplicate.sum()),
        inconsistent=int(y.inconsistent.sum()),
        overfill=int(y.overfill.sum()),
        market=int(y.market.sum()),
        backstop=int(y.backstop.sum()),
        buckets=len(aggregates),
    )
    return aggregates, stats, tag


def one(item):
    with tempfile.TemporaryDirectory(dir=SUB) as wd:
        path = Path(wd) / "month.parquet"
        retrieve(item, path)
        df = pq.read_table(path, columns=FIELDS, use_threads=False).to_pandas()
        return summarise(df, item.period)


def collect():
    SUB.mkdir(parents=True, exist_ok=True)
    files = []
    coverage = []
    code = sha(ROOT / "cascade_data.py")
    for item in receipts():
        f = SUB / (item.period + ".parquet")
        r = SUB / (item.period + ".json")
        if r.exists():
            o = json.loads(r.read_bytes())
        else:
            o = {}
        if o.get("code") != code or not f.exists() or o.get("digest") != sha(f):
            data, stats, check = one(item)
            data.to_parquet(f, index=False, compression="zstd")
            o = dict(
                **vars(item),
                **check,
                digest=sha(f),
                code=code,
                days=stats.to_dict(orient="records"),
            )
            r.write_text(json.dumps(o))
        assert o["sha256"] == item.sha256 and o["bytes"] == item.bytes
        coverage.extend(o.pop("days"))
        files.append(o)
        print(
            o["period"],
            o["native"],
            o["dates"],
            o["market"],
            o["duplicate"],
            o["inconsistent"],
            o["overfill"],
            flush=True,
        )
    assert len(files) == 16 and len(coverage) == 3 * (END - START)
    csv(pd.DataFrame(files), SRC / "cascade.csv")
    csv(pd.DataFrame(coverage), T / "cascade_coverage.csv.gz")


def read():
    dfs = []
    m = pd.read_csv(SRC / "cascade.csv")
    for r in m.itertuples():
        f = SUB / (r.period + ".parquet")
        assert sha(f) == r.digest
        dfs.append(pd.read_parquet(f))
    x = pd.concat(dfs, ignore_index=True)
    assert not x.duplicated(["coin", "minute"]).any()
    return x


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    collect()
