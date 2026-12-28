"""Pin public event sources. Raw third-party files stay outside Git."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
from hashlib import sha256
import json
import math
import urllib.error

import pandas as pd

from archive import CACHE, SOURCE, START, END, get, write_raw, universe

IRON_REV = "eee26d65606c9a2ab4d9844347461c6412da6659"
IRON = (
    "https://huggingface.co/datasets/ironflow/hyperliquid-liquidations/resolve/"
    + IRON_REV
    + "/data/fills/"
)
TARDIS = "https://datasets.tardis.dev/v1/binance-futures/"
NEWS = "https://www.binance.com/bapi/composite/v1/public/cms/article/list/query?type=1&catalogId={}&pageNo={}&pageSize=50"


def tardis_url(kind, d, sym):
    return f"{TARDIS}{kind}/{d:%Y/%m/%d}/{sym}.csv.gz"


def raw(item):
    file, url = item
    path = CACHE / file
    try:
        if not path.exists():
            b = get(url, wait=120)
            if file.endswith(".gz") and b[:2] != b"\x1f\x8b":
                raise ValueError("not gzip")
            if file.endswith(".parquet") and b[-4:] != b"PAR1":
                raise ValueError("not parquet")
            write_raw(path, b)
        else:
            b = path.read_bytes()
        return [file, sha256(b).hexdigest(), len(b), url]
    except urllib.error.HTTPError as e:
        return [file, "HTTP" + str(e.code), 0, url]


def fetch_events():
    items = []
    for d in pd.date_range(START, END, freq="MS", inclusive="left"):
        items.append(
            (f"bnliq/{d:%Y-%m}.csv.gz", tardis_url("liquidations", d, "PERPETUALS"))
        )
    for d in pd.date_range("2025-05-01", "2026-07-01", freq="MS"):
        items.append((f"iron/{d:%Y-%m}.parquet", f"{IRON}{d:%Y-%m}.parquet"))
    with ThreadPoolExecutor(3) as pool:
        result = list(pool.map(raw, items))
    manifest("events", result)


def manifest(label, rows):
    df = pd.DataFrame(rows, columns=["file", "sha256", "bytes", "url"])
    print(
        label,
        len(df),
        df.bytes.sum(),
        df.loc[df.bytes.eq(0), "file"].to_list()[:10],
        flush=True,
    )
    df.to_csv(SOURCE / (label + ".csv"), index=False)


def article(item):
    cat, page = item
    name = f"news/{cat}_{page}.json"
    m = raw((name, NEWS.format(cat, page)))
    f = (CACHE / name).read_bytes()
    if f[:2] == b"\x1f\x8b":
        f = gzip.decompress(f)
    c = json.loads(f)["data"]["catalogs"][0]
    assert c["catalogId"] == cat
    return m, c["articles"], c["total"]


def fetch_news():
    meta, rows = [], []
    for cat in (48, 161):
        m, a, n = article((cat, 1))
        meta.append(m)
        rows += a
        for i in range(2, math.ceil(n / 50) + 1):
            m, a, _ = article((cat, i))
            meta.append(m)
            rows += a
    manifest("cms", meta)
    a = pd.DataFrame(rows).drop_duplicates("code").sort_values("releaseDate")
    a["time"] = pd.to_datetime(a.releaseDate, unit="ms")
    a = a[(a.time >= START) & (a.time < END)]
    print(a.groupby(a.time.dt.year).size())
    a[["time", "title", "code"]].to_csv(CACHE / "news.csv", index=False)


def book_sample():
    # One day per quarter across three historical liquidity ranks.
    a = universe()
    mask = (
        a.execution.dt.day.eq(1)
        & a.execution.dt.month.isin([2, 5, 8, 11])
        & a["rank"].isin([6, 18, 36])
    )
    for row in a.loc[mask].itertuples():
        yield row.execution, row.symbol.rstrip("@") + "USDT", row.rank


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parts", choices=["events", "news"], nargs="+")
    for part in p.parse_args().parts:
        if part == "news":
            fetch_news()
        if part == "events":
            fetch_events()
