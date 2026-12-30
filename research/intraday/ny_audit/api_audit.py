"""Independent spot-check of all opening periods, including rejected days.

Use the current public futures klines interface separately from Data Vision.
For this date range New York advances on the second Sunday of March and
falls back on the first Sunday of November. No zoneinfo dependency here.
"""

import argparse
from datetime import date, timedelta
from concurrent.futures import ThreadPoolExecutor
import gzip
import json
import hashlib
import time
import pandas as pd
import numpy as np
from common import T, CACHE, MAJORS, SRC, get, cache_bytes, csv, ms
from sim import when
from vision import COLUMNS, API, minute_frame
from opportunities import select
from disputes import repair


def independent(day):
    y = int(day[:4])
    a = date(y, 3, 8)
    b = date(y, 11, 1)
    first = a + timedelta(days=(6 - a.weekday()) % 7)
    last = b + timedelta(days=(6 - b.weekday()) % 7)
    assert 2021 <= y <= 2026
    utc_hour = 14 if first <= date.fromisoformat(day) < last else 15
    return ms(day) + utc_hour * 3600000


def fetch(pair):
    day, s = pair
    t = independent(day)
    left = t - 35 * 60000
    right = t + 7 * 60000
    url = f"{API}klines?symbol={s}USDT&interval=1m&startTime={left}&endTime={right - 1}&limit=45"
    p = CACHE / "api_check" / (s + "_" + day + ".json.gz")
    if p.is_file():
        body = gzip.decompress(p.read_bytes())
    else:
        body = get(url, attempts=6)
        cache_bytes(p, gzip.compress(body, mtime=0))
        time.sleep(0.35)
    rows = json.loads(body)
    assert len(rows) == 42, (s, day, len(rows))
    assert all(
        int(r[0]) == left + i * 60000 and int(r[6]) == left + (i + 1) * 60000 - 1
        for i, r in enumerate(rows)
    )
    data = np.asarray(rows, dtype="f8")[:, [1, 2, 3, 4, 5, 7, 8, 9, 10]]
    return dict(
        asset=s,
        date=day,
        url=url,
        bytes=len(body),
        sha256=hashlib.sha256(body).hexdigest(),
        rows=len(rows),
    ), data


def main(workers, smoke):
    x = pd.read_csv(T / "calendar.csv.gz", float_precision="round_trip")
    x = x[x.weekday & (x.date >= "2021-01-01")].reset_index(drop=True)
    if smoke:
        x = x.iloc[[0, 2, 509, -1]].reset_index(drop=True)
    y = x.copy()
    tasks = [(str(d), s) for d in x.date for s in MAJORS]
    items = []
    meta = []
    live = {}
    with ThreadPoolExecutor(workers) as pool:
        for i, (r, bars) in enumerate(pool.map(fetch, tasks)):
            meta.append(r)
            live[r["date"], r["asset"]] = bars
            if i % 200 == 0 or i < 4:
                print(i, len(tasks), r["asset"], r["date"], flush=True)
    for s in MAJORS:
        a = minute_frame(s)
        original = a.to_numpy()
        b = (repair(a) if s == "ETH" else a).to_numpy()
        assert a.columns.tolist() == COLUMNS
        for i, rec in enumerate(x.itertuples()):
            assert when(rec.t) == independent(rec.date)
            block = live[rec.date, s]
            times = slice(rec.t - 35, rec.t + 7)

            def diff(table):
                return ~np.isclose(
                    table[times], block, rtol=1e-10, atol=1e-8, equal_nan=True
                )

            da, db = diff(original), diff(b)
            change = np.flatnonzero(da.any(1))
            opening = block[:35]
            volume = opening[:, 4]
            y.loc[i, s + "_valid"] = np.isfinite(opening).all() and (volume > 0).all()
            y.loc[i, s + "_start"] = opening[4, 3]
            y.loc[i, s + "_close"] = opening[-1, 3]
            y.loc[i, s + "_ret"] = opening[-1, 3] / opening[4, 3] - 1
            items.append(
                dict(
                    date=rec.date,
                    asset=s,
                    signal_ms=when(rec.t),
                    nonzero=(volume > 0).sum(),
                    open_px=opening[4, 3],
                    close_px=opening[-1, 3],
                    q=opening[5:, 5].sum(),
                    buy=opening[5:, 8].sum(),
                    entry_px=block[36, 0],
                    entry_size=block[36, 4],
                    diff_minutes=len(change),
                    diff_observed=da[:35].any(1).sum(),
                    diff_repaired=db.any(1).sum(),
                    diff_entry=db[36].sum(),
                    diff_prices=db[:35, :4].any(1).sum(),
                    diff_quote=db[:35, [5, 8]].any(1).sum(),
                    offsets=" ".join(map(str, change - 35)),
                )
            )
    y = select(y)
    z = pd.DataFrame(items)
    comp = x[["date", "signal", "asset", "side"]].merge(
        y[["date", "signal", "asset", "side"]], on="date", suffixes=("_archive", "_api")
    )
    comp["changed"] = (comp.signal_archive != comp.signal_api) | (
        comp.signal_api
        & (
            (comp.asset_archive != comp.asset_api)
            | (comp.side_archive != comp.side_api)
        )
    )
    print(
        "changed",
        comp.changed.sum(),
        "signals",
        y.signal.sum(),
        z.filter(regex="^diff").sum().to_dict(),
        flush=True,
    )
    if not smoke:
        csv(meta, "api_opening.csv.gz", SRC)
        csv(z, "api_opening.csv.gz")
        csv(comp, "api_selection.csv.gz")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    main(args.workers, args.smoke)
