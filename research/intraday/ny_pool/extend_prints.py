"""Reacquire the full public trades on and after the first possible prefix bind."""

import hashlib
import io
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd

from agg import PP, request
from base import HOURS, SRC, TEMP, read, save

CACHE = TEMP / "long"
CAP = 2_000_000


def download(row):
    import pyarrow as pa
    import pyarrow.csv as csv

    path = CACHE / f"{row.oid}.npz"
    if path.exists():
        return path
    checksum = request(row.url + ".CHECKSUM").decode().split()[0]
    content = request(row.url)
    assert row.sha256 == checksum == hashlib.sha256(content).hexdigest()
    epoch = pd.Timestamp(row.date).value // 1000000 + row.t * 60000
    total = 0
    kept = []
    with zipfile.ZipFile(io.BytesIO(content)) as z:
        assert len(z.namelist()) == 1
        with z.open(z.namelist()[0]) as f:
            first = f.readline().decode("utf-8-sig").strip()
        names = ["f" + str(i) for i in range(len(first.split(",")))]
        names[1:3] = ["price", "qty"]
        names[4:6] = ["ms", "maker"]
        types = {
            "price": pa.float64(),
            "qty": pa.float64(),
            "ms": pa.int64(),
            "maker": pa.bool_(),
        }
        with z.open(z.namelist()[0]) as f:
            reader = csv.open_csv(
                f,
                read_options=csv.ReadOptions(
                    column_names=names,
                    skip_rows=int(not first[0].isdigit()),
                    use_threads=False,
                    block_size=8 * 1024**2,
                ),
                convert_options=csv.ConvertOptions(
                    column_types=types, include_columns=list(types)
                ),
            )
            for batch in reader:
                total += len(batch)
                ts = batch.column(2).to_numpy() - epoch
                if not len(ts) or ts.min() >= 482 * 60000 or ts.max() < 60500:
                    continue
                mm = ts // 60000
                ok = ((mm == 1) | (mm == 241) | (mm == 421) | (mm == 481)) & (
                    ts % 60000 >= 500
                )
                if not ok.any():
                    continue
                sign = np.where(
                    batch.column(3).to_numpy(zero_copy_only=False)[ok], -1, 1
                )
                v = np.empty(ok.sum(), dtype=PP)
                v["offset"] = ts[ok]
                v["price"] = batch.column(0).to_numpy()[ok]
                v["qty"] = batch.column(1).to_numpy()[ok]
                assert (v["price"] > 0).all() and (v["qty"] > 0).all()
                kept.append(v[sign == np.where(mm[ok] == 1, row.side, -row.side)])
    assert total == row.rows
    trades = np.concatenate(kept)
    assert (np.diff(trades["offset"]) >= 0).all()
    result = {}
    for h in (0, *HOURS):
        ix = h * 60 + 1
        vals = trades[trades["offset"] // 60000 == ix].copy()
        vals["offset"] -= ix * 60000
        dollars = (vals["price"] * vals["qty"]).cumsum()
        stop = min(len(vals), int(np.searchsorted(dollars, CAP)) + 1)
        result["h" + str(h)] = vals[:stop]
        result["n" + str(h)] = len(vals)
    np.savez_compressed(path, **result)
    return path


def export():
    CACHE.mkdir(parents=True, exist_ok=True)
    x = read("core_archives", SRC)
    x = x[x.date >= "2025-10-13"]
    assert len(x) == 116
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs = {pool.submit(download, r): r.oid for r in x.itertuples()}
        missing = []
        for i, j in enumerate(as_completed(jobs)):
            try:
                j.result()
            except Exception as exc:
                print(jobs[j], repr(exc), flush=True)
                missing.append(jobs[j])
            if (i + 1) % 10 == 0:
                print("received", i + 1, flush=True)
        assert not missing, missing
    arrays = {}
    rows = []
    with np.load(SRC / "core_slices.npz") as old:
        for record in x.itertuples():
            oid = record.oid
            with np.load(CACHE / f"{oid}.npz") as f:
                for h in (0, *HOURS):
                    key = f"{oid}_h{h}"
                    a = old[key]
                    b = f["h" + str(h)]
                    total = int(f["n" + str(h)])
                    np.testing.assert_array_equal(a, b[: len(a)])
                    arrays[key] = b[len(a) :]
                    rows.append(
                        dict(
                            oid=oid,
                            hours=h,
                            original=len(a),
                            retained=len(b),
                            total=total,
                            truncated=len(b) < total,
                            kept_usd=(b["price"] * b["qty"]).sum(),
                        )
                    )
    save(pd.DataFrame(rows), SRC / "extended_windows.csv.gz")
    np.savez_compressed(SRC / "extended_slices.npz", **arrays)


if __name__ == "__main__":
    export()
