"""Observer-only check of the selection boundary, including archive-only names.

--discover refreshes the public directory snapshot. Ordinary reproduction
uses the committed contract/file list to avoid today's directory changes.
No end-of-study status or static contract rule is fed into a trading signal.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from urllib.parse import quote
from xml.etree import ElementTree

import numpy as np
import pandas as pd

from archive import CACHE, END, SOURCE, keys, pair, retrieve
from external import raw, manifest

S3 = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"
HUB = S3 + "?delimiter=/&prefix=data/futures/um/monthly/klines/"
INFO = "https://fapi.binance.com/fapi/v1/exchangeInfo"
COLS = ["kind", "period", "symbol", "status", "bytes", "sha256", "verified"]
FROZEN = SOURCE.parents[1] / "data9/public9.npz"


def directory(name, url):
    f = "catalog/" + name
    row = raw((f, url))
    assert row[2] > 0, url
    return (CACHE / f).read_bytes(), row


def listing(symbol):
    data, row = directory(symbol + ".xml", HUB + quote(symbol) + "/1d/")
    doc = ElementTree.fromstring(data)
    assert doc.findtext("./{*}IsTruncated") == "false"
    stem = f"data/futures/um/monthly/klines/{symbol}/1d/{symbol}-1d-"
    months = []
    for item in doc.findall("./{*}Contents/{*}Key"):
        name = item.text
        if not name.endswith(".zip"):
            continue
        assert name.startswith(stem)
        m = name[len(stem) : -4]
        if "2020-10" <= m < END[:7]:
            assert str(pd.Period(m, "M")) == m
            months.append(m)
    return row, ",".join(sorted(set(months)))


def discover(jobs):
    addresses = set()
    marker = ""
    meta = []
    while True:
        params = "&marker=" + quote(marker) if marker else ""
        data, log = directory(f"root-{len(meta)}.xml", HUB + params)
        meta.append(log)
        doc = ElementTree.fromstring(data)
        for node in doc.findall("./{*}CommonPrefixes/{*}Prefix"):
            key = node.text.split("/")[-2]
            if key.endswith("USDT"):
                addresses.add(key)
        if doc.findtext("./{*}IsTruncated") == "false":
            break
        nxt = doc.findtext("./{*}NextMarker")
        assert nxt and nxt != marker
        marker = nxt
    data, log = directory("info.json", INFO)
    meta.append(log)
    info = json.loads(data)
    types = {
        x["symbol"]: x.get("underlyingType", "")
        for x in info["symbols"]
        if x["symbol"].endswith("USDT")
    }
    onboard = {
        x["symbol"]: pd.to_datetime(x["onboardDate"], unit="ms")
        for x in info["symbols"]
        if x.get("onboardDate")
    }
    known = {pair(s) for s in np.load(FROZEN)["symbol"]}
    symbols = sorted(addresses | known | set(types))
    records = []
    with ThreadPoolExecutor(jobs) as pool:
        for i, (sym, (log, months)) in enumerate(
            zip(symbols, pool.map(listing, symbols))
        ):
            meta.append(log)
            records.append(
                dict(
                    symbol=sym,
                    frozen=int(sym in known),
                    directory=int(sym in addresses),
                    current_type=types.get(sym, ""),
                    snapshot_onboard_utc=onboard.get(sym, ""),
                    months=months,
                )
            )
            if not (i + 1) % 100:
                print(i + 1, len(symbols), sym, flush=True)
    manifest("catalog", meta)
    frame = pd.DataFrame(records)
    frame.to_csv(SOURCE / "catalog_pairs.csv", index=False)
    print(info.get("serverTime"), len(known), len(addresses), len(types), len(symbols))
    print(frame.groupby(["frozen", "directory", "current_type"]).size())


def contracts():
    return pd.read_csv(SOURCE / "catalog_pairs.csv", keep_default_na=False)


def fetch(kind, items, label, jobs):
    req = list(sorted(set(items)))
    print(kind, len(req), "requested", flush=True)
    counts = {}
    out = CACHE / (label + ".csv")
    with out.open("w") as f, ThreadPoolExecutor(jobs) as pool:
        writer = csv.writer(f)
        writer.writerow(COLS)
        for i, row in enumerate(
            pool.map(retrieve, [(kind, key, True) for key in req]), 1
        ):
            writer.writerow(row)
            counts[row[3]] = counts.get(row[3], 0) + 1
            if i % 500 == 0 or i == len(req):
                f.flush()
                print(label, i, counts, flush=True)
    assert set(counts) <= {"ok", "404"}


def extras():
    have = set(keys("d1"))
    return sorted(
        {
            (m, x.symbol)
            for x in contracts().itertuples()
            for m in x.months.split(",")
            if m
        }
        - have
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--discover", action="store_true")
    p.add_argument("--daily", action="store_true")
    a = p.parse_args()
    if a.discover:
        discover(a.jobs)
    if a.daily:
        fetch("d1", extras(), "outside_d1", a.jobs)
