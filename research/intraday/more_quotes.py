"""Second, disjoint first-of-month sample for probing execution selection bias.

Keep derived observations in the ignored local cache. No third-party quotes
or individual trades are published. Use at most two concurrent public requests.
"""

from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import io
import json
from pathlib import Path
import urllib.error
import numpy as np
import pandas as pd

from archive import CACHE, TABLE, get, universe
from external import tardis_url, manifest
from book import replay, summarize
import book

MORE = CACHE / "extension"
OLD = CACHE / "book"


def portion(added=True):
    a = universe()
    primary = a.execution.dt.month.isin([2, 5, 8, 11])
    mask = (a.execution.dt.day == 1) & (a["rank"].isin([6, 18, 36]))
    return [
        (v.execution, v.symbol.rstrip("@") + "USDT", v.rank)
        for v in a.loc[mask & (~primary if added else primary)].itertuples()
    ]


def capture(item):
    d, s, rank = item
    tag = f"{d:%Y-%m-%d}_{s}"
    frame = MORE / f"{tag}.parquet"
    snap = MORE / f"{tag}_snapshot.npz"
    meta = MORE / f"{tag}.json"
    code = sha256(Path(book.__file__).read_bytes()).hexdigest()
    if meta.exists() and snap.exists() and frame.exists():
        info = json.loads(meta.read_text())
        if (
            info["code"] == code
            and info["quotes_hash"] == sha256(snap.read_bytes()).hexdigest()
            and info["derived_hash"] == sha256(frame.read_bytes()).hexdigest()
        ):
            return info["source"], info["summary"]
    files = []
    source = []
    for kind in ["book_ticker", "trades"]:
        url = tardis_url(kind, d, s)
        name = f"extension/{tag}_{kind}.csv.gz"
        try:
            b = get(url, wait=180)
            assert b[:2] == b"\x1f\x8b"
            source.append([name, sha256(b).hexdigest(), len(b), url])
            files.append(io.BytesIO(b))
        except urllib.error.HTTPError as ex:
            if ex.code != 404:
                raise
            source.append([name, "HTTP404", 0, url])
    key = dict(day=d.strftime("%Y-%m-%d"), symbol=s, rank=int(rank))
    if len(files) < 2:
        return source, dict(**key, status="missing")
    storage = {}
    a, extra = replay(*files, d, capture=storage)
    assert len(a) == 192
    summary = dict(**key, status="ok", **extra, **summarize(a))
    a = a.assign(rank=rank, day=d, symbol=s, **extra)
    a.to_parquet(frame, index=False)
    np.savez(snap, **storage)
    info = dict(
        code=code,
        source=source,
        summary=summary,
        quotes_hash=sha256(snap.read_bytes()).hexdigest(),
        derived_hash=sha256(frame.read_bytes()).hexdigest(),
    )
    meta.write_text(json.dumps(info, default=lambda x: x.item()))
    return source, summary


def main():
    MORE.mkdir(exist_ok=True, parents=True)
    jobs = portion()
    assert len(jobs) == 141 and len(portion(False)) == 72
    assert not set(portion(False)).intersection(jobs)
    src, rows = [], []
    with ProcessPoolExecutor(2) as pool:
        for i, (files, row) in enumerate(pool.map(capture, jobs)):
            src.extend(files)
            rows.append(row)
            if (i + 1) % 5 == 0:
                print(
                    i + 1,
                    rows[-1]["day"],
                    sum(x[2] for x in src) // 2**20,
                    "MiB",
                    flush=True,
                )
    manifest("book_extension", src)
    f = pd.DataFrame(rows)
    f.to_csv(TABLE / "book_extension.csv", index=False, float_format="%.8g")
    print(f[["quotes", "trades", "valid", "attempts", "post_reject"]].sum())
    print(f.status.value_counts())


if __name__ == "__main__":
    main()
