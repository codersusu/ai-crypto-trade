"""Public first-of-month Tardis sample. Vendor receipt time is a proxy only."""

import gzip
import io
import hashlib
import json
import argparse
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.csv as pac
from common import CACHE, SRC, get, cache_bytes, csv
from opportunities import raw
from sim import when
from venue_trades import TIMES

ROOT = "https://datasets.tardis.dev/v1/binance-futures/book_snapshot_5/"
DEST = CACHE / "level5"
GRID = (0, 500, 2000)
COLUMNS = ["timestamp", "local_timestamp"] + [
    f"{side}[{idx}].{key}"
    for idx in range(5)
    for side in ("asks", "bids")
    for key in ("price", "amount")
]


def consume(px, q, amount):
    cap = np.cumsum(px * q)
    if cap[-1] + 1e-8 < amount:
        return np.nan, 0
    j = min(4, int(cap.searchsorted(amount)))
    units = q[: j + 1].sum() - (cap[j] - amount) / px[j]
    return amount / units, j + 1


def decode(content, row):
    stamps = np.array(
        [when(row.t + k) * 1000 + lag * 1000 for k in TIMES for lag in GRID]
    )
    sample = np.zeros((2, len(stamps), len(COLUMNS)))
    rev = np.zeros(2, dtype=int)
    last = np.zeros(2, dtype="i8")
    n = 0
    with gzip.GzipFile(fileobj=io.BytesIO(content)) as z:
        for batch in pac.open_csv(
            z,
            read_options=pac.ReadOptions(use_threads=False, block_size=1 << 22),
            convert_options=pac.ConvertOptions(
                include_columns=COLUMNS,
                column_types={
                    col: pa.float64() if j > 1 else pa.int64()
                    for j, col in enumerate(COLUMNS)
                },
            ),
        ):
            arr = np.column_stack(
                [col.to_numpy(zero_copy_only=False) for col in batch.columns]
            )
            if not len(arr):
                continue
            n += len(arr)
            for i in [0, 1]:
                t = arr[:, i].astype(np.int64)
                errors = int((np.diff(t, prepend=last[i]) < 0).sum())
                last[i] = t[-1]
                rev[i] += errors
                order = np.argsort(t, kind="stable") if errors else np.arange(len(t))
                ix = np.searchsorted(t[order], stamps, "right") - 1
                seen = order[np.maximum(ix, 0)]
                take = (ix >= 0) & (t[seen] >= sample[i, :, i])
                sample[i, take] = arr[seen[take]]
    obs = []
    for i, clock in enumerate(("exchange", "receipt")):
        for j, cut in enumerate(stamps):
            a = sample[i, j]
            assert a[i] <= cut
            offset = TIMES[j // len(GRID)]
            sign = row.side if offset < 10 else -row.side
            item = dict(
                date=row.date,
                asset=row.asset,
                minute=offset,
                side=int(sign),
                lag=GRID[j % len(GRID)],
                clock=clock,
                cutoff_us=int(cut),
                age_ms=(cut - a[i]) / 1000,
                delivery_ms=(a[1] - a[0]) / 1000,
                valid=False,
            )
            ask, asks, bid, bids = a[2:].reshape(5, 4).T
            if (
                np.isfinite(a).all()
                and (a > 0).all()
                and (np.diff(ask) > 0).all()
                and (np.diff(bid) < 0).all()
                and bid[0] < ask[0]
                and a[0] <= cut
                and (cut - a[i]) <= 5_000_000
            ):
                mid = (ask[0] + bid[0]) / 2
                px, q = (ask, asks) if sign > 0 else (bid, bids)
                item.update(
                    valid=True,
                    mid=mid,
                    spread_bp=1e4 * (ask[0] - bid[0]) / mid,
                    top=px[0] * q[0],
                    five=float(px @ q),
                )
                for amount in (600, 1200, 3000):
                    price, levels = consume(px, q, amount)
                    item["cost_" + str(amount)] = sign * (price / mid - 1) * 1e4
                    item["levels_" + str(amount)] = levels
            obs.append(item)
    return dict(
        rows=n, server_reversed=int(rev[0]), local_reversed=int(rev[1]), obs=obs
    )


def one(row):
    name = row.asset + "USDT"
    url = ROOT + row.date.replace("-", "/") + "/" + name + ".csv.gz"
    cache = DEST / (row.date + "_" + name + ".json")
    if cache.exists():
        return json.loads(cache.read_bytes())
    raw = get(url, timeout=140)
    result = dict(
        url=url,
        date=row.date,
        asset=row.asset,
        bytes=len(raw),
        sha256=hashlib.sha256(raw).hexdigest(),
        **decode(raw, row),
    )
    cache_bytes(cache, (json.dumps(result, sort_keys=True) + "\n").encode())
    print(row.date, result["rows"], flush=True)
    return result


def main(workers):
    x = raw()
    selection = x[x.date.str.endswith("-01")]
    with ThreadPoolExecutor(workers) as pool:
        results = list(pool.map(one, selection.itertuples()))
    obs = pd.DataFrame([i for r in results for i in r.pop("obs")])
    csv(pd.DataFrame(results).sort_index(axis=1), "binance_depth.csv", SRC)
    csv(obs.sort_index(axis=1), "binance_depth.csv.gz")
    t = obs.query("lag==500 & clock=='receipt' & minute in [1,241,242,421,481]")
    print(
        len(t),
        t.valid.sum(),
        t[["cost_600", "spread_bp", "top", "age_ms", "delivery_ms"]]
        .describe()
        .round(4),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=2)
    main(p.parse_args().workers)
