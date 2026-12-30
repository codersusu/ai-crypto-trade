"""Challenge apparent zero-volume periods against public daily trades and aggregates."""

import argparse
import hashlib
import io
import json
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.csv as csv

from agg import EPOCH, request, url
from base import OUT, SRC, TEMP, opens, read, save

CACHE = TEMP / "empty"


def find():
    from extract import tape

    m, _ = tape()
    x = opens()
    a = x.loc[(x.ret.abs() >= 0.006) | (x.bars == 34)]
    t = a.t.to_numpy()[:, None]
    offset = np.arange(-35, 540)
    mm = t + offset
    vol = m[a.row.to_numpy()[:, None], mm, 3]
    eligible = (offset < a.terminal.to_numpy()[:, None]) & (
        (a.bars.to_numpy()[:, None] == 35) | (offset < 0)
    )
    i, j = np.where(eligible & ~(vol > 0))
    miss = a.iloc[i][["oid", "symbol", "date", "day", "t"]].assign(
        minute=mm[i, j], offset=offset[j]
    )
    save(miss, SRC / "zero_candidates.csv.gz")
    print("empty windows/files", len(miss), miss.oid.nunique(), flush=True)


def file(a, kind, minutes):
    loc = url(a).replace("aggTrades", kind)
    check = request(loc + ".CHECKSUM")
    raw = request(loc)
    digest = hashlib.sha256(raw).hexdigest()
    assert check.decode().split()[0] == digest
    pos = 5 if kind == "aggTrades" else 4
    start = EPOCH + int(a.day) * 86400000
    ids = []
    count = 0
    use = np.zeros(1440, dtype=bool)
    use[minutes] = True
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        assert len(z.namelist()) == 1
        with z.open(z.namelist()[0]) as f:
            first = f.readline().decode("utf-8-sig")
        columns = ["f" + str(i) for i in range(len(first.strip().split(",")))]
        columns[0:3] = ["id", "px", "qty"]
        columns[pos] = "ms"
        columns[pos + 1] = "maker"
        schema = dict(
            id=pa.int64(),
            px=pa.float64(),
            qty=pa.float64(),
            ms=pa.int64(),
            maker=pa.bool_(),
        )
        with z.open(z.namelist()[0]) as f:
            blocks = csv.open_csv(
                f,
                read_options=csv.ReadOptions(
                    column_names=columns,
                    skip_rows=int(not first[:1].isdigit()),
                    block_size=8 * 1024**2,
                    use_threads=False,
                ),
                convert_options=csv.ConvertOptions(
                    column_types=schema, include_columns=list(schema)
                ),
            )
            for block in blocks:
                count += len(block)
                ms = block.column("ms").to_numpy()
                m = (ms - start) // 60000
                ok = (m >= 0) & (m < 1440) & use[m % 1440]
                if ok.any():
                    ids.append(block.filter(pa.array(ok)).to_pandas())
    data = pd.concat(ids, ignore_index=True) if ids else pd.DataFrame(columns=schema)
    data = data.drop_duplicates()
    assert not data.id.duplicated().any()
    assert data.px.gt(0).all() and data.qty.gt(0).all()
    data = data.sort_values(["ms", "id"])
    sums = {}
    for m, g in data.groupby((data.ms - start) // 60000):
        q = g.px * g.qty
        sums[int(m)] = dict(
            o=float(g.px.iloc[0]),
            c=float(g.px.iloc[-1]),
            v=float(g.qty.sum()),
            q=float(q.sum()),
            b=float(q[~g.maker].sum()),
            n=len(g),
        )
    meta = dict(
        oid=int(a.oid),
        kind=kind,
        url=loc,
        sha256=digest,
        bytes=len(raw),
        rows=count,
        matching=len(data),
    )
    return sums, meta


def inspect(g):
    a = next(g.itertuples())
    target = CACHE / (str(a.oid) + ".json")
    if target.exists():
        return json.loads(target.read_text())
    first, meta = file(a, "trades", g.minute.to_numpy())
    sources = [meta]
    alt = {}
    if first:
        alt, meta2 = file(a, "aggTrades", g.minute.to_numpy())
        sources.append(meta2)
    rows = []
    for r in g.itertuples():
        u, v = first.get(r.minute, {}), alt.get(r.minute, {})
        rows.append(
            dict(
                oid=int(r.oid),
                minute=int(r.minute),
                **{"trade_" + k: w for k, w in u.items()},
                **{"agg_" + k: w for k, w in v.items()},
            )
        )
    target.write_text(json.dumps([sources, rows]))
    return sources, rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--find", action="store_true")
    parser.add_argument("--workers", type=int, default=3)
    opts = parser.parse_args()
    CACHE.mkdir(exist_ok=True, parents=True)
    if opts.find:
        find()
    x = read("zero_candidates", SRC)
    records, results = [], []
    with ThreadPoolExecutor(max_workers=opts.workers) as pool:
        tasks = {pool.submit(inspect, g): key for key, g in x.groupby("oid")}
        for j, t in enumerate(as_completed(tasks)):
            try:
                meta, rows = t.result()
                records.extend(meta)
                results.extend(rows)
            except Exception as e:
                print(tasks[t], repr(e), flush=True)
            if (j + 1) % 20 == 0:
                print("checked", j + 1, flush=True)
    assert len(results) == len(x)
    save(pd.DataFrame(records).sort_values(["oid", "kind"]), SRC / "zero_archives.csv")
    df = x.merge(pd.DataFrame(results), on=["oid", "minute"], validate="1:1")
    df["confirmed"] = (df.trade_v > 0) & (df.agg_v > 0)
    df["agree"] = (
        df.confirmed
        & np.isclose(df.trade_v, df.agg_v, rtol=1.0e-6)
        & np.isclose(df.trade_q, df.agg_q, rtol=1.0e-6)
    )
    save(df, OUT / "zero_check.csv.gz")
    print(
        df.groupby(["confirmed", "agree"]).size(),
        df[df.confirmed].groupby("date").size(),
        flush=True,
    )


if __name__ == "__main__":
    main()
