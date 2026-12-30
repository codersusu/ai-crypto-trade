"""Two ETH dates with no reported minute volume during the requested fills.

Use prints independently, validate their own coverage, never bridge suspended
seconds using a forward price. Generate alternative bars, not a permanent patch.
"""

import json
import zipfile
import numpy as np
import pandas as pd
from common import CACHE, SRC, T, csv, get, digest, cache_bytes, minute, ms
from vision import BASE, API, package, unpack_minute, minute_frame, COLUMNS

DATES = ("2024-10-28", "2025-01-14")


def aggregate(d, kind):
    name = f"ETHUSDT-{kind}-{d}.zip"
    url = f"{BASE}futures/um/daily/{kind}/ETHUSDT/{name}"
    f = CACHE / name
    h = f.with_suffix(".CHECKSUM")
    if not h.exists():
        cache_bytes(h, get(url + ".CHECKSUM"))
    if not f.exists():
        cache_bytes(f, get(url, timeout=140))
    assert digest(f) == h.read_text().split()[0]
    with zipfile.ZipFile(f) as z:
        with z.open(z.namelist()[0]) as data:
            x = pd.read_csv(data)
    if kind == "aggTrades":
        x = x.rename(
            columns={"agg_trade_id": "id", "quantity": "qty", "transact_time": "time"}
        )
        x["quote_qty"] = x.price * x.qty
        x["n"] = x.last_trade_id - x.first_trade_id + 1
    else:
        x["n"] = 1
    assert x.id.is_unique and x.id.is_monotonic_increasing
    assert x.time.is_monotonic_increasing and x.price.min() > 0 and x.qty.min() > 0
    x["i"] = (x.time - ms(d)) // 60000
    assert x.i.between(0, 1439).all()
    x["V"] = x.qty * (~x.is_buyer_maker)
    x["Q"] = x.quote_qty * (~x.is_buyer_maker)
    k = (
        x.groupby("i")
        .agg(
            o=("price", "first"),
            h=("price", "max"),
            l=("price", "min"),
            c=("price", "last"),
            v=("qty", "sum"),
            q=("quote_qty", "sum"),
            n=("n", "sum"),
            V=("V", "sum"),
            Q=("Q", "sum"),
        )
        .reindex(range(1440))
    )
    return k, dict(
        date=d,
        source=kind,
        rows=len(x),
        gaps=int((x.id.diff() > 1).sum()),
        biggest_gap_ms=int(x.time.diff().max()),
        empty=k.v.isna().sum(),
        bytes=f.stat().st_size,
        sha256=digest(f),
        url=url,
    )


def rest(d):
    url = f"{API}klines?symbol=ETHUSDT&interval=1m&startTime={ms(d)}&endTime={ms(d) + 86400000 - 1}&limit=1500"
    f = CACHE / f"api_{d}.json"
    if not f.exists():
        cache_bytes(f, get(url))
    x = pd.DataFrame(json.loads(f.read_bytes()))
    y = x.iloc[:, [1, 2, 3, 4, 5, 7, 8, 9, 10]].astype(float)
    y.columns = COLUMNS
    assert (x[0] == ms(d) + np.arange(1440) * 60000).all()
    return y, dict(
        date=d,
        source="klines_api",
        rows=len(y),
        empty=y.v.eq(0).sum(),
        sha256=digest(f),
        bytes=f.stat().st_size,
        url=url,
    )


def build():
    primary = minute_frame("ETH")
    pieces = []
    meta = []
    for d in DATES:
        bars = primary.iloc[minute(d) : minute(d) + 1440].reset_index(drop=True)
        r, m = package("m1", "ETH", d)
        a, _ = unpack_minute(r, "m1", d)
        np.testing.assert_array_equal(a, bars.values)
        meta.append(
            dict(
                date=d,
                source="klines_day",
                empty=bars.v.eq(0).sum(),
                rows=len(bars),
                **m,
            )
        )
        frames = {"k": bars}
        for source in ["trades", "aggTrades", "api"]:
            y, info = rest(d) if source == "api" else aggregate(d, source)
            frames[source] = y
            info["revived"] = int(((bars.v == 0) & (y.v > 0)).sum())
            info["disappeared"] = int(((bars.v > 0) & ~(y.v > 0)).sum())
            info["ohlc_changed"] = int(
                (bars.iloc[:, :4].ne(y.iloc[:, :4]).any(axis=1) & (y.v > 0)).sum()
            )
            meta.append(info)
        part = pd.concat([x.add_prefix(k + "_") for k, x in frames.items()], axis=1)
        part.insert(0, "i", minute(d) + np.arange(1440))
        part.insert(0, "date", d)
        pieces.append(part)
        print(
            d,
            part[(part.k_v == 0) & (part.trades_v > 0)].shape,
            part.loc[
                (part.k_v == 0) & part.index.isin([901, 1201, 1261]),
                ["i", "k_o", "trades_o", "trades_v", "aggTrades_o", "api_o", "api_v"],
            ].to_string(index=False),
            flush=True,
        )
    csv(pd.concat(pieces), "disputes.csv.gz")
    csv(meta, "disputes.csv", SRC)


def repair(frame, rule="gaps"):
    if rule == "archive":
        return frame
    src = {"gaps": "trades", "days": "trades", "rest": "api", "agg": "aggTrades"}[rule]
    rows = pd.read_csv(T / "disputes.csv.gz", float_precision="round_trip")
    mask = rows[src + "_v"] > 0
    if rule == "gaps":
        mask &= rows.k_v == 0
    y = frame.copy()
    y.loc[rows.i[mask], COLUMNS] = rows.loc[
        mask, [src + "_" + col for col in COLUMNS]
    ].to_numpy()
    return y


if __name__ == "__main__":
    build()
