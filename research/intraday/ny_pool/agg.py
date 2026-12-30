"""Download public Binance USD-M daily aggregate prints and keep short audit slices.
No credentials, account APIs, order submission or persistent large archives.
"""

import argparse
import hashlib
import io
import json
import time
import urllib.parse
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd

from base import SRC, TEMP, opens, read, save

CACHE = TEMP / "agg"
EPOCH = 1609459200000
LOC = "https://data.binance.vision/data/futures/um/daily/aggTrades/"
H = [0, 4, 7, 8]
PP = np.dtype([("offset", "<i4"), ("price", "<f8"), ("qty", "<f8")])


def request(url):
    for k in range(3):
        try:
            with urllib.request.urlopen(url, timeout=75) as r:
                return r.read()
        except (OSError, ValueError):
            if k == 2:
                raise
            time.sleep(0.6 * (2**k))


def url(a):
    s = urllib.parse.quote(a.symbol.rstrip("@") + "USDT")
    return LOC + s + "/" + s + "-aggTrades-" + a.date + ".zip"


def parse(data, start):
    import pyarrow as pa
    import pyarrow.csv as csv

    cols = ["id", "price", "qty", "first", "last", "ms", "buyer_maker"]
    schema = dict(
        id=pa.int64(),
        price=pa.float64(),
        qty=pa.float64(),
        ms=pa.int64(),
        buyer_maker=pa.bool_(),
    )
    rows = gaps = order = pre = post = bad = 0
    prev_id = prev_ms = None
    dataframes = []
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        assert len(z.namelist()) == 1
        with z.open(z.namelist()[0]) as f:
            first = f.readline().decode("utf-8-sig")
            nn = len(first.strip().split(","))
            assert nn >= 7, first
            if nn > 7:
                cols += ["other" + str(i) for i in range(nn - 7)]
            top = not first[:1].isdigit()
            if top:
                assert first.lower().split(",")[5].strip() == "transact_time", first
        with z.open(z.namelist()[0]) as f:
            a = csv.open_csv(
                f,
                read_options=csv.ReadOptions(
                    column_names=cols,
                    skip_rows=int(top),
                    block_size=8 * 1024**2,
                    use_threads=False,
                ),
                convert_options=csv.ConvertOptions(
                    column_types=schema, include_columns=list(schema)
                ),
            )
            for block in a:
                raw = [v.to_numpy(zero_copy_only=False) for v in block.columns]
                ids, px, vol, ms, mk = raw
                if not len(ids):
                    continue
                rows += len(ids)
                gaps += int((np.diff(ids) != 1).sum()) + int(
                    prev_id is not None and ids[0] != prev_id + 1
                )
                order += int((np.diff(ms) < 0).sum()) + int(
                    prev_ms is not None and ms[0] < prev_ms
                )
                prev_id, prev_ms = ids[-1], ms[-1]
                invalid = (px <= 0) | (vol <= 0) | ~np.isfinite(px + vol)
                bad += int(invalid.sum())
                pre += int((ms < start // 86400000 * 86400000).sum())
                post += int((ms >= (start // 86400000 + 1) * 86400000).sum())
                j = (ms - start) // 60000
                take = (~invalid) & (
                    ((j >= -35) & (j < 0))
                    | (j == 1)
                    | (j == 241)
                    | (j == 421)
                    | (j == 481)
                )
                if take.any():
                    dataframes.append(
                        pd.DataFrame({k: v[take] for k, v in zip(schema, raw)})
                    )
    df = (
        pd.concat(dataframes, ignore_index=True)
        if dataframes
        else pd.DataFrame(columns=schema)
    )
    dup = df.id.duplicated(keep=False)
    if dup.any():
        df = df[~dup]
    df = df.sort_values(["ms", "id"])
    return df, dict(
        rows=rows,
        gaps=gaps,
        backward=order,
        invalid=bad,
        pre=pre,
        post=post,
        duplicate_windows=int(dup.sum()),
    )


def collect(a):
    target = CACHE / (str(a.oid) + ".json")
    pack = CACHE / (str(a.oid) + ".npz")
    if target.exists() and pack.exists():
        return json.loads(target.read_text())
    u = url(a)
    record = dict(oid=a.oid, symbol=a.symbol, date=a.date, url=u)
    try:
        cs = request(u + ".CHECKSUM")
        data = request(u)
        sha = hashlib.sha256(data).hexdigest()
        assert sha == cs.decode().split()[0], "archive hash mismatch"
        record.update(
            sha256=sha, bytes=len(data), check_sha=hashlib.sha256(cs).hexdigest()
        )
        start = EPOCH + int(a.day) * 86400000 + int(a.t) * 60000
        df, info = parse(data, start)
        j = (df.ms.to_numpy() - start) // 60000
        base = df[j < 0]
        prices = base.groupby((base.ms - start) // 60000).price.last()
        ret = prices.get(-1, np.nan) / prices.get(-31, np.nan) - 1
        record.update(
            info,
            bars=len(prices),
            ret=float(ret),
            delta_bp=float((ret - a.ret) * 10000),
            error="",
        )
        saved = {}
        for h in H:
            ix = 60 * h + 1
            g = df[j == ix]
            # buyer_maker true means a seller crossed the bid
            side = int(np.sign(a.ret)) * (1 if h == 0 else -1)
            g = g[g.buyer_maker == (side < 0)]
            off = g.ms.to_numpy() - start - ix * 60000
            p = g.price.to_numpy()
            v = g.qty.to_numpy()
            arr = np.empty(len(g), dtype=PP)
            arr["offset"] = off
            arr["price"] = p
            arr["qty"] = v
            saved["h" + str(h)] = arr[off >= 500]
        np.savez_compressed(pack, **saved)
        target.write_text(json.dumps(record, sort_keys=False))
    except Exception as ex:
        record.update(error=type(ex).__name__ + " " + str(ex)[:180])
    return record


def pack(records, name):
    save(pd.DataFrame(records).sort_values("oid"), SRC / (name + "_archives.csv.gz"))
    keyed = {}
    for rec in records:
        if rec["error"]:
            continue
        oid = rec["oid"]
        with np.load(CACHE / (str(oid) + ".npz")) as z:
            for k in z.files:
                keyed[str(oid) + "_" + k] = z[k]
    np.savez_compressed(SRC / (name + "_slices.npz"), **dict(sorted(keyed.items())))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--name", default="sample")
    opts = parser.parse_args()
    CACHE.mkdir(exist_ok=True, parents=True)
    ids = read(opts.name, SRC).oid.drop_duplicates().sort_values()
    x = opens().loc[ids]
    records = []
    with ThreadPoolExecutor(max_workers=opts.workers) as pool:
        futures = [pool.submit(collect, a) for a in x.itertuples()]
        for t in as_completed(futures):
            r = t.result()
            records.append(r)
            if r["error"] or len(records) % 20 == 0:
                print(len(records), "/", len(ids), r["oid"], r["error"], flush=True)
    records.sort(key=lambda r: r["oid"])
    pack(records, opts.name)
    print(
        "ok",
        sum(not r["error"] for r in records),
        "bytes",
        sum(r.get("bytes", 0) for r in records),
    )


if __name__ == "__main__":
    main()
