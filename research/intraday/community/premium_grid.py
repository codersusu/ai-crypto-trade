"""Versioned input for both signals and quiet periods at the three ranks."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import tempfile
import io
import json
import urllib.error
import zipfile

import numpy as np
import pandas as pd

from public_data import CACHE, SRC, location
from market import csv
from quotes import sha, fetch
from premium_minutes import HOME
from panel import calendar

DEST = CACHE / "premium_grid"
RANKS = np.array([6, 18, 36])
CODE = Path(__file__)


def universe():
    z, r = calendar()
    ids = r[:, RANKS - 1].ravel()
    assert len(ids) == 6480 and not z.symbol.loc[ids].isin(["BTC", "ETH"]).any()
    return z.loc[np.unique(np.r_[ids, ids - 1])]


def parse(path, period):
    with zipfile.ZipFile(path) as z:
        names = [name for name in z.namelist() if name.endswith(".csv")]
        assert len(names) == 1
        data = z.read(names[0])
    x = pd.read_csv(
        io.BytesIO(data),
        header=None,
        skiprows=int(not data[:1].isdigit()),
        usecols=range(7),
    )
    n = len(x)
    x = x.drop_duplicates()
    dt = pd.Timestamp(period, tz="UTC")
    count = (dt.days_in_month if len(period) == 7 else 1) * 1440
    diff = x[0] - dt.value // 1000000
    if not ((diff % 60000 == 0) & (diff // 60000).between(0, count - 1)).all():
        raise ValueError(f"{period} inconsistent clock")
    good = (
        (x[6] == x[0] + 59999)
        & (x[2] >= x[[1, 4]].max(axis=1))
        & (x[3] <= x[[1, 4]].min(axis=1))
    )
    good &= np.isfinite(x[[1, 2, 3, 4]]).all(axis=1) & ~x[0].duplicated(keep=False)
    grid = np.full(count, np.nan)
    grid[diff[good].to_numpy(dtype=np.int64) // 60000] = x[4][good].to_numpy()
    return grid.reshape(-1, 1440), dict(
        rows=n,
        duplicate=n - len(x),
        invalid=int((~good).sum()),
        available=int(np.isfinite(grid).sum()),
    )


def download(s, p):
    _, url = location("premium1", p, s.rstrip("@") + "USDT")
    base = dict(symbol=s, period=p, url=url, status="ok", sha256="", bytes=0)
    local = HOME / f"{s}-{p}.zip"
    try:
        with tempfile.TemporaryDirectory(dir=DEST) as d:
            if local.is_file() and local.with_suffix(".json").is_file():
                rec = json.loads(local.with_suffix(".json").read_bytes())
                assert rec["url"] == url and rec["sha256"] == sha(local)
                path, digest, size = local, rec["sha256"], local.stat().st_size
            else:
                path, digest, size = fetch(url, Path(d), timeout=45)
            grid, stat = parse(path, p)
            return grid, base | dict(sha256=digest, bytes=size) | stat
    except urllib.error.HTTPError as ex:
        if ex.code != 404:
            raise
        n = pd.Timestamp(p).days_in_month if len(p) == 7 else 1
        return np.full((n, 1440), np.nan), base | dict(
            status="404", rows=0, duplicate=0, invalid=0, available=0
        )


def one(task, *, offline=False):
    s, m, dates, rows = task
    out = DEST / f"{s}-{m}.npz"
    info = out.with_suffix(".json")
    if info.exists() and out.exists():
        rec = json.loads(info.read_bytes())
        if (
            rec["parser"] == sha(CODE)
            and rec["data"] == sha(out)
            and rec["rows"] == rows
        ):
            return rec
    assert not offline, (s, m)
    original, meta = download(s, m)
    logs = [meta]
    values = np.empty((len(rows), 1440))

    def status(a):
        return int(np.isfinite(a).sum())

    for i, day in enumerate(dates):
        hourly = original[pd.Timestamp(day).day - 1]
        if status(hourly) < 1440:
            alternative, entry = download(s, day)
            logs.append(entry)
            daily = alternative[0]
            use = ~np.isfinite(hourly) & np.isfinite(daily)
            entry["restored"] = int(use.sum())
            entry["overlap_mismatch"] = int((np.abs(daily - hourly) > 1e-10).sum())
            values[i] = np.where(use, daily, hourly)
        else:
            values[i] = hourly
    np.savez_compressed(out, rows=np.array(rows, dtype="i4"), value=values)
    rec = dict(
        parser=sha(CODE),
        data=sha(out),
        logs=logs,
        rows=rows,
        known=status(values),
        expected=values.size,
    )
    info.write_text(json.dumps(rec))
    return rec


def tasks():
    records = universe()
    assert len(records) == 9002
    for (s, m), dates in records.groupby(["symbol", "month"], sort=True):
        yield (s, m, dates.date.dt.strftime("%Y-%m-%d").tolist(), dates.index.tolist())


def read():
    result = {}
    for task in tasks():
        s, m, _, rows = task
        one(task, offline=True)
        with np.load(DEST / f"{s}-{m}.npz", allow_pickle=False) as archive:
            assert np.array_equal(archive["rows"], rows)
            result.update(zip(rows, archive["value"]))
    assert len(result) == 9002
    return result


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    jobs = list(tasks())
    assert len(jobs) == 1622
    logs = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        for i, (task, rec) in enumerate(zip(jobs, pool.map(one, jobs)), 1):
            for j, row in enumerate(rec["logs"]):
                logs.append(
                    {
                        **dict(restored=0, overlap_mismatch=0),
                        **row,
                        "parser": rec["parser"],
                        "data": rec["data"],
                        "expected": rec["expected"] if j == 0 else 0,
                        "known": rec["known"] if j == 0 else 0,
                    }
                )
            if i % 25 == 0 or i == len(jobs):
                print(i, task[:2], len(logs), rec["known"], rec["expected"], flush=True)
    x = pd.DataFrame(logs)
    print(
        x.status.value_counts().to_dict(),
        x.known.sum(),
        x.expected.sum(),
        x.restored.sum(),
        x.overlap_mismatch.sum(),
        flush=True,
    )
    csv(x, SRC / "premium_grid.csv.gz")


if __name__ == "__main__":
    main()
