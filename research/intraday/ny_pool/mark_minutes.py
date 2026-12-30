"""One-minute mark risk audit against the archived five-minute intervals."""

import argparse
import hashlib
import io
import json
import urllib.parse
import urllib.error
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd

from agg import request
from base import SRC, TEMP, read, save

DIR = TEMP / "minute_mark"
OLDDAY = "2022-05-12"


def endpoint(sym, day):
    s = urllib.parse.quote(sym.rstrip("@")) + "USDT"
    return (
        "https://data.binance.vision/data/futures/um/daily/markPriceKlines/"
        + s
        + "/1m/"
        + s
        + "-1m-"
        + day
        + ".zip"
    )


def parse(sym, day):
    url = endpoint(sym, day)
    try:
        try:
            with urllib.request.urlopen(url, timeout=60) as f:
                raw = f.read()
        except urllib.error.HTTPError as error:
            if error.code == 404:
                url = endpoint(sym, day[:7]).replace("/daily/", "/monthly/")
            raw = request(url)
        except OSError:
            raw = request(url)
        sha = hashlib.sha256(raw).hexdigest()
        assert request(url + ".CHECKSUM").decode().split()[0] == sha
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            assert len(z.namelist()) == 1
            data = z.read(z.namelist()[0]).lstrip(b"\xef\xbb\xbf")
        a = np.loadtxt(
            io.BytesIO(data),
            delimiter=",",
            usecols=[0, 1, 2, 3, 4, 6],
            skiprows=int(not data[:1].isdigit()),
        )
    except urllib.error.HTTPError as e:
        if e.code != 404:
            raise
        start = pd.Timestamp(day).value // 1000000
        url = (
            "https://fapi.binance.com/fapi/v1/markPriceKlines?"
            + urllib.parse.urlencode(
                dict(
                    symbol=sym.rstrip("@") + "USDT",
                    interval="1m",
                    startTime=start,
                    endTime=start + 86400000 - 1,
                    limit=1500,
                )
            )
        )
        raw = request(url)
        sha = hashlib.sha256(raw).hexdigest()
        a = np.array(json.loads(raw), dtype=float)[:, [0, 1, 2, 3, 4, 6]]
    stamp = pd.Timestamp(day).value // 1000000 + np.arange(1440) * 60000
    if "/monthly/" in url:
        a = a[(a[:, 0] >= stamp[0]) & (a[:, 0] <= stamp[-1])]
    t, o, h, lo, c, end = a.T
    assert (
        (np.diff(t) > 0).all()
        and np.isin(t, stamp).all()
        and np.array_equal(end, t + 59999)
    )
    assert (
        np.isfinite(a).all()
        and (h >= np.maximum(o, c)).all()
        and (lo <= np.minimum(o, c)).all()
        and (lo > 0).all()
    )
    aligned = np.full((1440, 3), np.nan)
    aligned[np.searchsorted(stamp, t)] = np.column_stack((lo, h, c))
    return aligned, dict(symbol=sym, date=day, url=url, bytes=len(raw), sha256=sha)


def one(row, n):
    dest = DIR / f"{row.oid}.npz"
    if dest.exists():
        with np.load(dest) as z:
            return z["matrix"], json.loads(z["meta"].item())
    day, meta = parse(row.symbol, row.date)
    parts = [meta]
    start = int(row.t)
    val = day[start : start + n]
    if len(val) < n:
        after, log = parse(
            row.symbol, str((pd.Timestamp(row.date) + pd.Timedelta(days=1)).date())
        )
        parts.append(log)
        val = np.vstack([val, after[: n - len(val)]])
    if row.date == OLDDAY and row.symbol == "LUNA@":
        val = np.vstack([day[600:start], val])
    assert np.isfinite(val).all(), (row.oid, "missing inside risk window")
    matrix = np.rint(val * 1.0e8).astype("<i8")
    assert np.max(abs(matrix / 1.0e8 - val)) < 1.0e-10
    np.savez_compressed(dest, matrix=matrix, meta=json.dumps(parts))
    return matrix, parts


def fetch(workers):
    DIR.mkdir(exist_ok=True, parents=True)
    z = read("expanded", SRC)
    with np.load(SRC / "tape_market.npz") as data:
        assert np.array_equal(z.oid, data["oid"])
        lengths = np.diff(data["hour_ptr"]) * 60
    keep = {}
    info = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs = {
            pool.submit(one, a, int(n)): a.oid for a, n in zip(z.itertuples(), lengths)
        }
        for j, q in enumerate(as_completed(jobs)):
            try:
                obs, parts = q.result()
                keep[jobs[q]] = obs
                info.extend(parts)
            except Exception as e:
                print("missing", jobs[q], type(e).__name__, e, flush=True)
            if (j + 1) % 100 == 0:
                print("mark checks", j + 1, len(keep), flush=True)
    assert len(keep) == len(z)
    save(
        pd.DataFrame(info).drop_duplicates().sort_values(["date", "symbol"]),
        SRC / "mark_archives.csv.gz",
    )
    data = [keep[k] for k in z.oid]
    offsets = np.r_[0, np.cumsum(list(map(len, data)))]
    np.savez_compressed(
        SRC / "minute_mark.npz",
        oid=z.oid.to_numpy(),
        offsets=offsets,
        changes=np.diff(np.vstack(data), axis=0, prepend=0),
    )


def extend(workers):
    """Only store the extra minutes needed by the longer signed-volume exits."""
    global DIR
    with (
        np.load(SRC / "direction_market.npz") as actual,
        np.load(SRC / "tape_market.npz") as ref,
    ):
        ids = ref["oid"]
        assert np.array_equal(ids, actual["oid"])
        start = np.diff(ref["hour_ptr"]) * 60
        end = np.diff(actual["hour_ptr"]) * 60
    x = read("expanded", SRC)
    assert np.array_equal(x.oid, ids)
    loc = np.flatnonzero(end > start)
    DIR = DIR.parent / "more_marks"
    DIR.mkdir(exist_ok=True, parents=True)
    records = []
    data = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs = [
            pool.submit(one, a, int(end[i]))
            for a, i in zip(x.iloc[loc].itertuples(), loc)
        ]
        with np.load(SRC / "minute_mark.npz") as old:
            prior = np.cumsum(old["changes"], axis=0)
            ptr = old["offsets"]
        for job, i in zip(jobs, loc):
            z, source = job.result()
            shift = len(z) - end[i]
            assert np.array_equal(z[: shift + start[i]], prior[ptr[i] : ptr[i + 1]])
            data.append(z[shift + start[i] :])
            records.extend(source)
    offsets = np.r_[0, np.cumsum(list(map(len, data)))]
    save(
        pd.DataFrame(records).drop_duplicates().sort_values(["date", "symbol"]),
        SRC / "extra_archives.csv.gz",
    )
    np.savez_compressed(
        SRC / "extra_marks.npz",
        oid=ids[loc],
        offsets=offsets,
        changes=np.diff(np.vstack(data), axis=0, prepend=0),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--extend", action="store_true")
    opts = p.parse_args()
    if opts.extend:
        extend(opts.workers)
    else:
        fetch(opts.workers)
