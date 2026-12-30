"""Independent OKX / Bitget Dec trade archive decoder.

Their archive dates for trades start at 16:00 UTC on the preceding day.
Read both sides of that boundary for a US session. Retain the exchange time.
"""

import argparse
import io
import json
import zipfile
import time
import hashlib
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
import pandas as pd
import requests
import pyarrow as pa
import pyarrow.csv as pac
from common import SRC, MAJORS, ms, csv, get, cache_bytes, digest
from venue_sources import DIR

BGLIST = "https://www.bitget.com/v1/statistics/public/download/getPublicDataV2"
OKRAW = "https://static.okx.com/cdn/okex/traderecords/trades/daily"
D = DIR / "trades"
D.mkdir(parents=True, exist_ok=True)
DAY = 86400000
TIMES = (0, 1, 6, 241, 242, 246, 247, 421, 426, 481, 486)
pa.set_cpu_count(1)


def listing(asset, spot, date):
    key = "spot" if spot else "perp"
    path = D / f"bitget_{asset}_{key}_{date}_list.json"
    if not path.exists():
        body = dict(
            displaySymbol=asset + "USDT",
            businessLine=1 if spot else 2,
            businessType=2,
            dateType=1,
            beginTimeStr=date,
            endTimeStr=date,
        )
        for k in range(5):
            try:
                reply = requests.post(BGLIST, json=body, timeout=35)
                reply.raise_for_status()
                data = reply.json()["data"]
                if not data:
                    raise ValueError((date, "listing"))
                cache_bytes(path, (json.dumps(data, sort_keys=True) + "\n").encode())
                break
            except (OSError, ValueError, KeyError):
                if k == 4:
                    raise
                time.sleep(2**k)
    urls = [x["fileUrl"] for x in json.loads(path.read_bytes())]
    assert all(v.startswith("https://img.bitgetimg.com/online/trades/") for v in urls)
    assert len(set(urls)) == len(urls)
    return sorted(urls)


def okx(asset, spot, date):
    pair = asset + "-USDT" + ("" if spot else "-SWAP")
    return [f"{OKRAW}/{date.replace('-', '')}/{pair}-trades-{date}.zip"]


def decode(payload, venue, multiplier):
    ok = venue == "okx"
    cols = (
        ["created_time", "price", "size", "trade_id", "side"]
        if ok
        else ["timestamp", "price", "size(base)", "trade_id", "side"]
    )
    types = [pa.int64(), pa.float64(), pa.float64(), pa.int64(), pa.string()]
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        assert len(archive.namelist()) == 1
        with archive.open(archive.namelist()[0]) as source:
            x = pac.read_csv(
                source,
                read_options=pac.ReadOptions(use_threads=False, block_size=1 << 20),
                convert_options=pac.ConvertOptions(
                    include_columns=cols,
                    column_types=dict(zip(cols, types, strict=True)),
                ),
            )
    t, p, q, ids = [x[c].to_numpy() for c in cols[:4]]
    side = x["side"].to_numpy()
    assert (
        ((side == "buy") | (side == "sell")).all() and (p > 0).all() and (q > 0).all()
    )
    return t, p, np.where(side == "buy", q * multiplier, -q * multiplier), ids


def candles(stamp, px, qty, start):
    j = (stamp - start) // 60000
    assert j.min() >= 0 and j.max() < 1440 and np.all(np.diff(j) >= 0)
    k = np.r_[0, np.flatnonzero(np.diff(j)) + 1]
    last = np.r_[k[1:] - 1, len(j) - 1]
    ix = j[k]
    y = np.zeros((1440, 9))
    y[:, :4] = np.nan
    y[ix, 0] = px[k]
    y[ix, 1] = np.maximum.reduceat(px, k)
    y[ix, 2] = np.minimum.reduceat(px, k)
    y[ix, 3] = px[last]
    y[ix, 6] = last + 1 - k
    for v, z in [(4, np.abs(qty)), (7, np.maximum(qty, 0))]:
        y[ix, v] = np.add.reduceat(z, k)
        y[ix, v + 1] = np.add.reduceat(z * px, k)
    return y


def kind_name(venue, s, spot, day):
    return venue + "_" + s + ("_spot_" if spot else "_perp_") + day


def chunks(name):
    return D / (name + ".npz"), D / (name + ".json")


def download(venue, s, spot, day):
    name = kind_name(venue, s, spot, day)
    data, meta = chunks(name)
    if meta.exists() and data.exists():
        record = json.loads(meta.read_bytes())
        if digest(data) == record["parsed"]:
            return record
    utc0 = ms(day) - 8 * 3600000
    urls = (okx if venue == "okx" else listing)(s, spot, day)
    multiplier = 1.0
    if venue == "okx" and not spot:
        multiplier = float(
            json.loads((SRC / ("okx_" + s + "_contract.json")).read_bytes())["ctVal"]
        )
    records = []
    pieces = []
    for url in urls:
        payload = get(url, timeout=160)
        raw = decode(payload, venue, multiplier)
        pieces.append(raw)
        records.append(
            dict(
                url=url,
                sha256=hashlib.sha256(payload).hexdigest(),
                rows=len(raw[0]),
                bytes=len(payload),
                first=int(raw[0][0]),
                last=int(raw[0][-1]),
            )
        )
        del payload
    t, p, q, ids = [np.concatenate(v) for v in zip(*pieces, strict=True)]
    del pieces
    flipped = int((np.diff(t) < 0).sum())
    wrong_id = int((np.diff(ids) <= 0).sum())
    dupe = 0
    if flipped or wrong_id:
        a = np.lexsort((ids, t))
        t = t[a]
        p = p[a]
        q = q[a]
        ids = ids[a]
        duplicated = np.r_[False, np.diff(ids) == 0]
        if duplicated.any():
            dupe = int(duplicated.sum())
            ix = np.flatnonzero(duplicated)
            assert all((v[ix] == v[ix - 1]).all() for v in [t, p, q])
            t, p, q, ids = [v[~duplicated] for v in (t, p, q, ids)]
    outside = (t < utc0) | (t >= utc0 + DAY)
    prepost = int(outside.sum())
    if prepost:
        if prepost > len(t) * 0.05:
            raise ValueError((name, t[0], t[-1], len(t), prepost))
        t, p, q, ids = [v[~outside] for v in (t, p, q, ids)]
    bars = candles(t, p, q, utc0)
    pick = np.zeros(len(t), dtype=bool)
    if not spot:
        for period in (ms(day), ms(day) - DAY):
            for k in TIMES:
                left = period + (15 * 60 + k) * 60000
                i, j = np.searchsorted(t, [left, left + 62000])
                pick[i:j] = True
    body = io.BytesIO()
    np.savez_compressed(body, bars=bars, ts=t[pick], px=p[pick], qty=q[pick])
    cache_bytes(data, body.getvalue())
    mark = dict(
        venue=venue,
        asset=s,
        side="spot" if spot else "perp",
        day=day,
        begin=utc0,
        mult=multiplier,
        rows=len(t),
        outside=prepost,
        reversed=flipped,
        id_nonascending=wrong_id,
        duplicates=dupe,
        subsecond=int((t % 1000 != 0).sum()),
        gap_ms=int(np.diff(t).max()),
        empty=int((bars[:, 6] == 0).sum()),
        kept=int(pick.sum()),
        parsed=digest(data),
        files=records,
    )
    cache_bytes(meta, (json.dumps(mark, sort_keys=True) + "\n").encode())
    return mark


def dates(venue):
    # The 28th 15:00 UTC observation is inside Bitget's last released file.
    # No signal on 28 Dec. Require later coverage if a position is simulated.
    end = "2026-12-28" if venue == "bitget" else "2026-12-29"
    return pd.date_range("2026-11-30", end).strftime("%Y-%m-%d").tolist()


def collect(venue, workers, days=None):
    rows = []
    fails = []
    start = time.monotonic()
    with ThreadPoolExecutor(workers) as pool:
        tasks = {
            pool.submit(download, venue, asset, spot, day): (asset, spot, day)
            for day in days or dates(venue)
            for asset in MAJORS
            for spot in [False, True]
        }
        for f in as_completed(tasks):
            try:
                r = f.result()
                rows.append(r)
                if len(rows) % 10 == 0 or len(rows) < 5:
                    print(
                        venue,
                        len(rows),
                        r["day"],
                        r["asset"],
                        r["side"],
                        r["rows"],
                        r["subsecond"],
                        r["duplicates"],
                        r["outside"],
                        round(time.monotonic() - start, 1),
                        flush=True,
                    )
            except Exception as e:
                fails.append(tasks[f])
                print("failed", tasks[f], repr(e)[:150], flush=True)
    if fails:
        raise RuntimeError(fails)
    if days:
        return
    files = []
    for r in sorted(rows, key=lambda x: (x["day"], x["asset"], x["side"])):
        for f in r.pop("files"):
            files.append(dict(day=r["day"], asset=r["asset"], side=r["side"], **f))
    csv(files, venue + "_files.csv.gz", SRC)
    x = pd.DataFrame(rows).sort_values(["day", "asset", "side"])
    csv(x, venue + "_extract.csv", SRC)
    print(
        venue,
        x[["rows", "subsecond", "reversed", "duplicates", "outside", "empty", "kept"]]
        .sum()
        .to_dict(),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("venue", choices=["bitget", "okx"])
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--dates", nargs="*")
    a = p.parse_args()
    collect(a.venue, a.workers, a.dates)
