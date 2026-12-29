"""Read-only public Bybit V5 history. Each archive page has an explicit data cutoff."""

from __future__ import annotations

import argparse
from datetime import date
import hashlib
import time
import urllib.error
import urllib.request

import numpy as np
import orjson
import pandas as pd
import zstandard as zstd

from quotes import CACHE, D1, epoch_ms
from orb_data import COINS, FIRST
from public_data import SRC
from market import csv

OUT = CACHE / "bybit"
ENDPOINT = "https://api.bybit.com/v5/market/"
ITEMS = ("filters", "fund", "m1", "mark1")
BASE = date(2024, 1, 3)  # previous minute required by sizing engine
STEP = {"BTC": 0.001, "ETH": 0.01}
M = 60_000
MS = 1440 * M


def pages(c, kind, stop=D1):
    s = c + "USDT"
    query = "?category=linear&symbol=" + s
    if kind == "filters":
        yield 0, 0, ENDPOINT + "instruments-info" + query
        return
    isfund = kind == "fund"
    stride = 35 * MS if isfund else 1000 * M
    path = dict(fund="funding/history", m1="kline", mark1="mark-price-kline")[kind]
    end = epoch_ms(stop)
    for a in range(epoch_ms(BASE), end, stride):
        b = min(end, a + stride)
        prefix = ENDPOINT + path + query
        if isfund:
            url = prefix + f"&startTime={a}&endTime={b - 1}&limit=200"
        else:
            url = prefix + f"&interval=1&start={a}&end={b - 1}&limit=1000"
        yield a, b, url


def constituents(obj, c, kind, a, b):
    if obj["retCode"] != 0:
        raise ValueError((obj["retCode"], obj.get("retMsg", "")))
    result = obj["result"]
    assert result["category"] == "linear"
    r = result["list"]
    symbol = c + "USDT"
    if kind == "filters":
        assert len(r) == 1 and r[0]["symbol"] == symbol
        f = r[0]["lotSizeFilter"]
        assert float(f["qtyStep"]) == float(f["minOrderQty"]) == STEP[c]
        assert float(f["minNotionalValue"]) == 5
        return [r[0]]
    if kind == "fund":
        assert all(x["symbol"] == symbol for x in r) and len(r) < 200
        v = [(x["fundingRateTimestamp"], x["fundingRate"]) for x in r]
    else:
        assert result["symbol"] == symbol
        v = r
    rows = np.array(v[::-1], float)
    assert rows.ndim == 2 and rows.shape[1] == {"m1": 7, "mark1": 5, "fund": 2}[kind]
    assert np.isfinite(rows).all()
    ids = rows[:, 0].astype(np.int64)
    assert (ids >= a).all() and (ids < b).all() and (ids % M == 0).all()
    assert (np.diff(ids) > 0).all()
    if kind != "fund":
        o, h, low, z = rows[:, 1:5].T
        assert (h >= np.maximum(o, z)).all() and (low <= np.minimum(o, z)).all()
        assert (low > 0).all() and (rows[:, 5:] >= 0).all()
    return rows


def call(url):
    for i in range(5):
        time.sleep(0.35)
        try:
            with urllib.request.urlopen(url, timeout=30) as f:
                data = f.read()
            y = orjson.loads(data)
            if y["retCode"] == 0:
                return data
            if y["retCode"] != 10006:
                raise ValueError((y["retCode"], y.get("retMsg", "")))
            time.sleep(61)
        except urllib.error.HTTPError as e:
            if e.code < 500 and e.code != 429:
                raise
            time.sleep(70 if e.code == 429 else 2 ** (i + 1))
        except (OSError, ValueError) as e:
            print("request", i, str(e)[:100], flush=True)
            time.sleep(2 ** (i + 1))
    raise RuntimeError(url)


def group(c, kind, fetch=False, stop=D1):
    meta = []
    records = []
    for i, (a, b, url) in enumerate(pages(c, kind, stop)):
        p = OUT / f"{c}_{kind}_{a}_{b}.zst"
        saved = p.exists()
        if not saved and not fetch:
            raise FileNotFoundError(p)
        data = (
            zstd.ZstdDecompressor().decompress(p.read_bytes()) if saved else call(url)
        )
        y = orjson.loads(data)
        rows = constituents(y, c, kind, a, b)
        if not saved:
            p.write_bytes(zstd.ZstdCompressor(level=7).compress(data))
        meta.append(
            dict(
                asset=c,
                kind=kind,
                start=a,
                stop=b,
                server_ms=y.get("time"),
                records=len(rows),
                bytes=len(data),
                sha256=hashlib.sha256(data).hexdigest(),
                payload_sha=hashlib.sha256(orjson.dumps(y["result"])).hexdigest(),
                url=url,
            )
        )
        records.append(rows)
        if not saved and i % 60 == 0:
            print("page", kind, c, i, str(pd.Timestamp(a, unit="ms")), flush=True)
    if kind == "filters":
        return records[0][0], meta
    arr = np.concatenate(records)
    return arr, meta


def bars(c, kind, stop=D1):
    r, _ = group(c, kind, False, stop)
    if kind == "fund":
        return r[r[:, 0] >= epoch_ms(FIRST)]
    y = np.full(((stop - BASE).days * 1440, 9 if kind == "m1" else 4), np.nan)
    ids = (r[:, 0].astype(np.int64) - epoch_ms(BASE)) // M
    assert (np.diff(ids) > 0).all()
    y[ids, : r.shape[1] - 1] = r[:, 1:]
    return y


def gather(items, stop=D1):
    OUT.mkdir(exist_ok=True, parents=True)
    meta = []
    for kind in items:
        for c in COINS:
            rows, offset = group(c, kind, True, stop)
            meta.extend(offset)
            print("complete", kind, c, len(rows), flush=True)
    if set(items) == set(ITEMS) and stop == D1:
        csv(pd.DataFrame(meta), SRC / "bybit_v5.csv.gz")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("items", nargs="*", choices=ITEMS)
    p.add_argument("--stop", type=date.fromisoformat, default=D1)
    args = p.parse_args()
    gather(args.items or ITEMS, args.stop)
