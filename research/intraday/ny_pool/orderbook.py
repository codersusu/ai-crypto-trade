"""Top-five Binance Futures snapshots, licensed free sample on first calendar days."""

import argparse
import gzip
import hashlib
import io
import json
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd

from agg import EPOCH
from base import HOURS, OUT, SRC, TEMP, opens, read, save

NAMES = ["B2", "B36", "U36", "C36", "ALT"]
DIR = TEMP / "top5"
FIELDS = ["timestamp", "local_timestamp"] + [
    f"{s}[{level}].{key}"
    for level in range(5)
    for s in ["asks", "bids"]
    for key in ["price", "amount"]
]
LAGS = (500, 5000)


def sample():
    p = read("decisions")
    sel = p[p.date.str.endswith("-01")]
    ids = np.unique(sel[NAMES].to_numpy())
    x = opens().iloc[ids[ids >= 0]][
        ["oid", "symbol", "date", "day", "t", "step", "ret"]
    ]
    for name in NAMES:
        x[name] = x.oid.isin(sel[name])
    assert len(x) == 100
    return x


def collect(a):
    import pyarrow as pa
    import pyarrow.csv as csv

    target = DIR / f"{a.oid}.json"
    if target.exists():
        return json.loads(target.read_text())
    path = (
        "https://datasets.tardis.dev/v1/binance-futures/book_snapshot_5/"
        + a.date.replace("-", "/")
        + "/"
        + urllib.parse.quote(a.symbol.rstrip("@"))
        + "USDT.csv.gz"
    )
    meta = dict(oid=a.oid, symbol=a.symbol, date=a.date, url=path, error="")
    try:
        with urllib.request.urlopen(path, timeout=140) as r:
            data = r.read()
        meta.update(bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
        t = EPOCH + a.day * 86400000 + a.t * 60000
        cuts = np.array(
            [(t + (h * 60 + 1) * 60000 + w) * 1000 for h in (0, *HOURS) for w in LAGS]
        )
        best = np.zeros((2, len(cuts), len(FIELDS)))
        rows = 0
        with gzip.GzipFile(fileobj=io.BytesIO(data)) as z:
            feed = csv.open_csv(
                z,
                read_options=csv.ReadOptions(block_size=8 * 1024**2, use_threads=False),
                convert_options=csv.ConvertOptions(
                    include_columns=FIELDS,
                    column_types={
                        col: pa.int64() if j < 2 else pa.float64()
                        for j, col in enumerate(FIELDS)
                    },
                ),
            )
            for batch in feed:
                rows += len(batch)
                for k in (0, 1):
                    stamps = batch.column(k).to_numpy()
                    if not len(stamps):
                        continue
                    order = None
                    if (np.diff(stamps) < 0).any():
                        order = np.argsort(stamps, kind="stable")
                        stamps = stamps[order]
                    ix = stamps.searchsorted(cuts, "right") - 1
                    keep = (ix >= 0) & (stamps[ix] >= best[k, :, k])
                    if not keep.any():
                        continue
                    j = ix[keep] if order is None else order[ix[keep]]
                    best[k, keep] = np.column_stack(
                        [c.to_numpy(zero_copy_only=False)[j] for c in batch.columns]
                    )
        meta.update(rows=rows)
        obs = []
        for k, clock in enumerate(("exchange", "receipt")):
            for j, limit in enumerate(cuts):
                b = best[k, j]
                assert b[k] <= limit
                side = np.sign(a.ret) * (1 if j < 2 else -1)
                age = (limit - b[k]) / 1000
                lag = (b[1] - b[0]) / 1000
                px, sz, bid, q = b[2:].reshape(5, 4).T
                clean = bool(
                    np.all(np.isfinite(b))
                    and np.all(b > 0)
                    and px[0] > bid[0]
                    and (np.diff(px) > 0).all()
                    and (np.diff(bid) < 0).all()
                )
                obs.append(
                    dict(
                        oid=int(a.oid),
                        step=a.step,
                        hours=(0, *HOURS)[j // 2],
                        lag=LAGS[j % 2],
                        clock=clock,
                        side=int(side),
                        age_ms=age,
                        delivery_ms=lag,
                        valid=bool(clean and age <= 2000),
                        **dict(zip(FIELDS, b.tolist())),
                    )
                )
        target.write_text(json.dumps((meta, obs)))
        return meta, obs
    except Exception as e:
        meta["error"] = type(e).__name__ + " " + str(e)[:160]
        return meta, []


def fetch(workers):
    DIR.mkdir(exist_ok=True, parents=True)
    metadata = []
    raw = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs = [pool.submit(collect, a) for a in sample().itertuples()]
        for t in as_completed(jobs):
            meta, obs = t.result()
            metadata.append(meta)
            raw.extend(obs)
            if meta["error"] or len(metadata) % 10 == 0:
                print(len(metadata), meta["oid"], meta["error"], flush=True)
    save(pd.DataFrame(metadata).sort_values("oid"), SRC / "book_archives.csv")
    if raw:
        save(
            pd.DataFrame(raw).sort_values(["oid", "hours", "lag", "clock"]),
            SRC / "levels.csv.gz",
        )


def fill(x, nominal):
    a = x[FIELDS[2:]].to_numpy(dtype=float).reshape(5, 4)
    ask, ask_qty, bid, bid_qty = a.T
    mid = (ask[0] + bid[0]) / 2
    target = np.floor(nominal / (mid * x.step) + 1.0e-10) * x.step
    px, sz = (ask, ask_qty) if x.side == 1 else (bid, bid_qty)
    used = np.minimum(np.maximum(0, target - np.r_[0, np.cumsum(sz)[:-1]]), sz)
    good = target > 0 and used.sum() >= target - 1.0e-8
    vwap = (used @ px) / used.sum() if good else np.nan
    half = 1.0e4 * (ask[0] - bid[0]) / mid / 2
    return dict(
        covered=good,
        half=half,
        usd_top=px[0] * sz[0],
        usd_five=px @ sz,
        slip=x.side * 1.0e4 * (vwap - px[0]) / mid,
        cost=x.side * 1.0e4 * (vwap / mid - 1),
    )


def metrics():
    raw = read("levels", SRC)
    x = sample()
    records = []
    for _, a in raw.iterrows():
        for size in (100, 600, 1200):
            detail = fill(a, size) if a.valid else {}
            records.append(
                dict(
                    oid=a.oid,
                    hours=a.hours,
                    lag=a.lag,
                    clock=a.clock,
                    target=size,
                    valid=a.valid,
                    delivery=a.delivery_ms,
                    **detail,
                )
            )
    z = pd.DataFrame(records).merge(x[["oid", *NAMES]], on="oid")
    save(z, OUT / "snapshot_test.csv.gz")
    summary = []
    for name in ["all", *NAMES]:
        mask = x[name] if name != "all" else np.ones(len(x), bool)
        count = mask.sum()
        g = z[z[name]] if name != "all" else z
        for (lag, clock, size), q in g.groupby(["lag", "clock", "target"]):
            s = q[q.valid]
            complete = s.cost.dropna()
            summary.append(
                dict(
                    rule=name,
                    clock=clock,
                    lag=lag,
                    usd=size,
                    n_files=count,
                    expected=count * 4,
                    seen=len(q),
                    valid=len(s),
                    full=len(complete),
                    full_ratio=len(complete) / (count * 4),
                    late_or_bad=len(q) - len(s),
                    delivery_ms=s.delivery.median(),
                    p95_delivery=s.delivery.quantile(0.95),
                    median_half=s.half.median(),
                    median_slip=s.slip.median(),
                    median_all=complete.median(),
                    mean=complete.mean(),
                    p95=complete.quantile(0.95),
                    over3=(complete > 3).mean(),
                    over7=(complete > 7).mean(),
                )
            )
    save(pd.DataFrame(summary), OUT / "depth.csv")


if __name__ == "__main__":
    arg = argparse.ArgumentParser()
    arg.add_argument("--fetch", action="store_true")
    arg.add_argument("--workers", type=int, default=2)
    opts = arg.parse_args()
    if opts.fetch:
        fetch(opts.workers)
    metrics()
