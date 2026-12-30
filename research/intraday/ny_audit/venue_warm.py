"""M2 warm-up, 5-minute corroboration, settlement marks and lower-frequency OI."""

from concurrent.futures import ThreadPoolExecutor
import argparse
import io
import gzip
import json
from urllib.parse import urlencode
import pandas as pd
import numpy as np
from common import SRC, MAJORS, ms, csv, get, cache_bytes, digest
from venue_sources import FIRST, LAST, DAYS, DIR, OKX, GATE, BG, retrieve

HISTORY = ms("2026-09-01")
FIVE = 300000


def gate_candles(url, path, records):
    if not path.exists():
        cache_bytes(path, get(url))
    x = pd.read_csv(
        io.BytesIO(gzip.decompress(path.read_bytes())),
        header=None,
        names=["s", "v", "c", "h", "l", "o"],
    )
    records.append(
        dict(
            name=path.name,
            url=url,
            rows=len(x),
            sha256=digest(path),
            bytes=path.stat().st_size,
        )
    )
    x["ms"] = x.s * 1000
    return x


def gate_warm(s, records):
    size = float(
        json.loads((SRC / f"gate_{s}_contract.json").read_bytes())["quanto_multiplier"]
    )
    parts = []
    spot = []
    for tag in ["202609", "202610", "202611"]:
        url = f"https://download.gatedata.org/futures_usdt/candlesticks_5m/{tag}/{s}_USDT-{tag}.csv.gz"
        a = gate_candles(url, DIR / f"gate_{s}_{tag}.csv.gz", records)
        a["v"] *= size
        # Older Gate archives publish contracts, not actual quote turnover.
        a["q"] = a.v * (a.h + a.l + a.c) / 3
        a["estimate"] = 1
        parts.append(a.drop(columns="s"))
    api = pd.read_csv(SRC / f"gate_{s}_5m.csv.gz", float_precision="round_trip")
    api["estimate"] = 0
    month = pd.concat(parts)
    common = month.merge(api, on="ms", suffixes=("_archive", "_api"))
    print(
        "gate",
        s,
        "overlap",
        len(common),
        "bar discrepancies",
        sum(common.c_archive != common.c_api),
        "volume ratio",
        np.median(common.v_archive / common.v_api),
        flush=True,
    )
    for d in pd.date_range("2026-11-30", "2026-12-28").strftime("%Y%m%d"):
        url = f"https://download.gatedata.org/spot/candlesticks_1m/{d[:6]}/{s}_USDT-{d}.csv.gz"
        a = gate_candles(url, DIR / f"gate_spot_{s}_{d}.csv.gz", records)
        a["q"] = a.v * (a.h + a.l + a.c) / 3
        spot.append(a.drop(columns="s"))
    save(pd.concat(spot), "gate", s, "spot", 60000, ms("2026-11-30"), LAST)
    return pd.concat([month[month.ms < api.ms.min()], api])


def other_warm(venue, s, records):
    items = []
    limit = 300 if venue == "okx" else 200
    for start in range(HISTORY, LAST, limit * FIVE):
        end = min(start + limit * FIVE, LAST)
        if venue == "okx":
            url = (
                OKX
                + "market/history-candles?"
                + urlencode(
                    dict(instId=s + "-USDT-SWAP", bar="5m", after=end, limit=limit)
                )
            )
        else:
            url = (
                BG
                + "history-candles?"
                + urlencode(
                    dict(
                        symbol=s + "USDT",
                        productType="USDT-FUTURES",
                        granularity="5m",
                        startTime=start,
                        endTime=end,
                        limit=limit,
                    )
                )
            )
        response = retrieve(f"{venue}_{s}_warm_{start}", url, records, 0.20)
        for record in response:
            stamp = int(record[0])
            if not start <= stamp < end:
                continue
            if venue == "okx":
                assert record[8] == "1"
            vol, quote = record[6:8] if venue == "okx" else record[5:7]
            items.append((stamp, *map(float, record[1:5]), float(vol), float(quote), 0))
    return pd.DataFrame(items, columns="ms o h l c v q estimate".split())


def mark_history(venue, s, records):
    mark = []
    if venue == "gate":
        for start in range(FIRST, LAST, 5 * 86400000):
            end = min(start + 5 * 86400000, LAST)
            u = (
                GATE
                + "candlesticks?"
                + urlencode(
                    {
                        "contract": "mark_" + s + "_USDT",
                        "interval": "5m",
                        "from": start // 1000,
                        "to": end // 1000 - 1,
                    }
                )
            )
            z = retrieve(f"gate_{s}_marks_{start}", u, records)
            mark.extend(
                (int(row["t"]) * 1000, *[float(row[k]) for k in ["o", "h", "l", "c"]])
                for row in z
            )
    else:
        size = 100 if venue == "okx" else 200
        coarse = []
        for d in DAYS:
            begin = ms(d) + 54000000
            stop = begin + 500 * 60000
            if venue == "okx":
                u = (
                    OKX
                    + "rubik/stat/contracts/open-interest-history?"
                    + urlencode(
                        dict(
                            instId=s + "-USDT-SWAP",
                            period="1H",
                            begin=begin - 10800000,
                            end=stop,
                            limit=100,
                        )
                    )
                )
                z = retrieve(f"okx_{s}_oi_hourly_{d}", u, records)
                coarse.extend((int(v[0]), float(v[1])) for v in z)
            for start in range(begin, stop, size * 60000):
                end = min(start + size * 60000, stop)
                if venue == "okx":
                    u = (
                        OKX
                        + "market/history-mark-price-candles?"
                        + urlencode(
                            dict(
                                instId=s + "-USDT-SWAP", bar="1m", after=end, limit=size
                            )
                        )
                    )
                else:
                    u = (
                        BG
                        + "history-mark-candles?"
                        + urlencode(
                            dict(
                                symbol=s + "USDT",
                                productType="USDT-FUTURES",
                                granularity="1m",
                                startTime=start,
                                endTime=end,
                                limit=size,
                            )
                        )
                    )
                z = retrieve(f"{venue}_{s}_marks_{start}", u, records, 0.21)
                mark.extend(
                    (int(r[0]), *map(float, r[1:5]))
                    for r in z
                    if start <= int(r[0]) < end
                )
        if coarse:
            csv(
                pd.DataFrame(coarse, columns=["ms", "oi"]).sort_values("ms"),
                f"okx_{s}_oi_hourly.csv.gz",
                SRC,
            )
    z = pd.DataFrame(mark, columns="ms o h l c".split())
    return z


def save(z, venue, s, kind, step, start, end):
    y = z[(z.ms >= start) & (z.ms < end)].sort_values("ms").drop_duplicates()
    assert y.ms.is_unique and (y.ms % step == 0).all()
    assert (
        (y.l > 0).all()
        and (y.l <= y.c).all()
        and (y.l <= y.o).all()
        and (y.h >= y.c).all()
        and (y.h >= y.o).all()
    )
    expected = (
        (end - start) // step if kind != "mark" or venue == "gate" else len(DAYS) * 500
    )
    print(venue, s, kind, len(y), "missing", expected - len(y), flush=True)
    y.to_parquet(DIR / f"{venue}_{s}_{kind}.parquet", index=False)


def work(venue, s):
    records = []
    x = gate_warm(s, records) if venue == "gate" else other_warm(venue, s, records)
    save(x, venue, s, "5m", FIVE, HISTORY, LAST)
    marks = mark_history(venue, s, records)
    save(marks, venue, s, "mark", FIVE if venue == "gate" else 60000, FIRST, LAST)
    csv(records, f"{venue}_{s}_warm.csv.gz", SRC)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("venues", nargs="*", default=["okx", "bitget", "gate"])
    with ThreadPoolExecutor(4) as th:
        tasks = [th.submit(work, v, s) for v in p.parse_args().venues for s in MAJORS]
        for task in tasks:
            task.result()
