"""Read the discounted quote-currency contracts from their own public archives."""

from __future__ import annotations

import json
import time
import urllib.request
import numpy as np
import pandas as pd

from quotes import CACHE, D1, cal, sha
from public_data import RAW, SRC, acquire, monthdays, FUND, epoch_ms
from bfarchive import COINS, JAN, START
from market import csv
import tape

SPECS = "https://fapi.binance.com/fapi/v1/exchangeInfo"


def schedules():
    path = CACHE / "usdc_specs.json"
    if not path.exists():
        with urllib.request.urlopen(SPECS, timeout=25) as f:
            data = f.read()
        if not json.loads(data)["symbols"]:
            raise ValueError("contracts")
        path.write_bytes(data)
    obj = json.loads(path.read_bytes())
    rows = []
    for y in obj["symbols"]:
        if y["symbol"] not in [s + "USDC" for s in COINS]:
            continue
        d = {k["filterType"]: k for k in y["filters"]}
        rows.append(
            dict(
                symbol=y["symbol"],
                margin=y["marginAsset"],
                step=d["MARKET_LOT_SIZE"]["stepSize"],
                minimum=d["MIN_NOTIONAL"]["notional"],
                tick=d["PRICE_FILTER"]["tickSize"],
                server_ms=obj["serverTime"],
                url=SPECS,
                digest=sha(path),
            )
        )
    assert len(rows) == 2
    csv(pd.DataFrame(rows), SRC / "usdc_filters.csv")


def funding(s):
    left = epoch_ms(JAN)
    end = epoch_ms(D1)
    records = []
    while left < end:
        path = RAW / f"{s}_rates_{left}.json"
        url = FUND + f"?symbol={s}&startTime={left}&endTime={end - 1}&limit=1000"
        if not path.exists():
            with urllib.request.urlopen(url, timeout=35) as f:
                data = f.read()
            if not isinstance(json.loads(data), list):
                raise ValueError("rates")
            path.write_bytes(data)
        y = json.loads(path.read_bytes())
        assert all(r["symbol"] == s and left <= r["fundingTime"] < end for r in y)
        records.append(
            dict(
                kind="funding_api",
                tag=str(left),
                symbol=s,
                bytes=path.stat().st_size,
                sha256=sha(path),
                url=url,
            )
        )
        if len(y) < 1000:
            break
        left = y[-1]["fundingTime"] + 1
    return records


def run():
    RAW.mkdir(exist_ok=True, parents=True)
    tape.OUT.mkdir(exist_ok=True, parents=True)
    schedules()
    meta = []
    for symbol in COINS:
        s = symbol + "USDC"
        meta.extend(funding(s))
        for kind in ("m1", "mark1", "fund"):
            for tag in monthdays(START if kind == "m1" else JAN, D1):
                meta.append(acquire(kind, s, tag))
            print(s, kind, len(meta), flush=True)
    for tag in ["2025-12", "2026-01", "2026-11"]:
        meta.append(acquire("spot", "USDCUSDT", tag))
    for day in cal(JAN, D1):
        if day.day != 1:
            continue
        for sym in COINS:
            s = sym + "USDC"
            t = time.monotonic()
            a = tape.get_month(s, day, "auto")
            meta.extend(dict(kind="aggTrades", tag=y["period"], **y) for y in a["raw"])
            print(
                s,
                day,
                sum(y["rows"] for y in a["raw"]),
                a["size"],
                round(time.monotonic() - t, 1),
                flush=True,
            )
    for date in cal(JAN, D1):
        for sym in COINS:
            meta.append(acquire("oi", sym + "USDC", str(date)))
        if date.day == 1:
            print("oi", date, flush=True)
    csv(pd.DataFrame(meta).fillna(np.nan), SRC / "usdc_sources.csv.gz")


if __name__ == "__main__":
    run()
