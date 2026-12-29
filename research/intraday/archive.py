"""Public USD-M archives for an already lagged, historical universe. No signed endpoints."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import csv
import io
import os
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile

import pandas as pd

HERE = Path(__file__).resolve().parent
CACHE = HERE / "cache"
TABLE = HERE / "tables"
SOURCE = HERE / "sources"
ROOT = HERE.parents[1]
ADMIT = ROOT / "results/round9/admissions.csv.gz"
START, END = "2021-01-01", "2026-12-01"  # half open
URL = "https://data.binance.vision/data/futures/um/"
OUTAGES = ["2021-05-19", "2022-05-12", "2022-11-09", "2024-08-05", "2025-10-10"]
TYPES = {
    "m1": "klines/1m",
    "d1": "klines/1d",
    "h1": "klines/1h",
    "m5": "klines/5m",
    "mark": "markPriceKlines/5m",
    "premium": "premiumIndexKlines/5m",
    "fund": "fundingRate",
    "oi": "metrics",
    "mark1": "markPriceKlines/1m",
    "premium1": "premiumIndexKlines/1m",
}


def universe(n=36):
    cols = ["signal", "execution", "rank", "symbol", "median30"]
    a = pd.read_csv(ADMIT, usecols=cols, parse_dates=cols[:2])
    s = a[(a.execution >= START) & (a.execution < END) & (a["rank"] <= n)].copy()
    assert ((s.execution - s.signal).dt.days == 2).all()
    assert s.groupby("execution").size().eq(n).all()
    assert len(s) == n * (pd.Timestamp(END) - pd.Timestamp(START)).days
    assert not s.duplicated(["execution", "symbol"]).any()
    assert not s.duplicated(["execution", "rank"]).any()
    return s.sort_values(["execution", "rank"]).reset_index(drop=True)


def pair(s):
    return s.rstrip("@") + "USDT"


def keys(kind, n=36):
    a = universe(n)
    # Include bounded warm-up and a day after drop-out to unwind. Never require
    # a following day/month for membership. Unknown archives stay in the manifest.
    if kind == "d1":
        # Observer-only: re-read preceding 90 calendar days from a different
        # resolution, never use later performance to repair membership.
        months = a.signal.dt.to_period("M")
        first = (a.signal - pd.Timedelta(days=89)).dt.to_period("M")
        periods = set()
        for delta in range(4):
            q = months - delta
            keep = q >= first
            periods.update(zip(q[keep].astype(str), a.symbol[keep].map(pair)))
        return sorted(periods)
    if kind == "oi":
        a = a[a.execution >= "2021-12-01"]
        days = set(zip(a.execution.dt.strftime("%Y-%m-%d"), a.symbol.map(pair)))
        return sorted(days)
    syms = a.symbol.map(pair)
    periods = set()
    for delta in [0, -2, 1]:
        t = a.execution + pd.Timedelta(days=delta)
        periods.update(zip(t.dt.strftime("%Y-%m"), syms))
    # Exit coverage on the first day after each scheduled outage.
    delayed = (a.execution + pd.Timedelta(days=1)).isin(pd.DatetimeIndex(OUTAGES))
    resume = a.execution[delayed] + pd.Timedelta(days=2)
    periods.update(zip(resume.dt.strftime("%Y-%m"), syms[delayed]))
    return sorted(item for item in periods if item[0] < END[:7])


def location(kind, date, symbol):
    parts = TYPES[kind].split("/")
    sub = "/" + parts[1] if len(parts) == 2 else ""
    freq = ("-" + parts[1]) if sub else "-" + parts[0]
    name = f"{symbol}{freq}-{date}.zip"
    period = "daily" if len(date) == 10 else "monthly"
    path = f"{period}/{parts[0]}/{symbol}{sub}/{name}"
    return CACHE / kind / name, URL + urllib.parse.quote(path)


def get(url, wait=75, attempts=4):
    for i in range(attempts):
        try:
            with urllib.request.urlopen(url, timeout=wait) as r:
                body = r.read()
                if not body:
                    raise IOError("empty response")
                return body
        except urllib.error.HTTPError as e:
            if e.code in (400, 401, 403, 404) or i + 1 == attempts:
                raise
            delay = e.headers.get("Retry-After", "")
            time.sleep(int(delay) if delay.isdigit() else 2**i)
        except (OSError, EOFError):
            if i + 1 == attempts:
                raise
            time.sleep(2**i)
    raise RuntimeError(url)


def write_raw(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(path.suffix + f".{os.getpid()}.part")
    part.write_bytes(data)
    os.replace(part, path)


def retrieve(item):
    kind, (date, symbol), check = item
    path, url = location(kind, date, symbol)
    state = "ok"
    dgst = verified = ""
    size = 0
    try:
        if path.exists():
            b = path.read_bytes()
        else:
            b = get(url)
            with zipfile.ZipFile(io.BytesIO(b)) as z:
                if len(z.namelist()) != 1 or z.testzip() is not None:
                    raise ValueError("zip/CRC")
            write_raw(path, b)
        size = len(b)
        dgst = sha256(b).hexdigest()
        if check:
            checksum = path.with_suffix(".CHECKSUM")
            if not checksum.exists():
                write_raw(checksum, get(url + ".CHECKSUM"))
            verified = str(int(checksum.read_text().split()[0] == dgst))
            if verified != "1":
                state = "checksum mismatch"
    except urllib.error.HTTPError as e:
        state = ("sha" if size else "") + str(e.code)
    except Exception as e:
        state = type(e).__name__ + " " + str(e)[:75]
    return (kind, date, symbol, state, size, dgst, verified)


def download(kind, jobs, n=36, check=False):
    items = keys(kind, n)
    start = time.monotonic()
    counts = {}
    total = 0
    print(kind, len(items), "expected", flush=True)
    CACHE.mkdir(exist_ok=True)
    with (
        (CACHE / f"manifest_{kind}.csv").open("w") as out,
        ThreadPoolExecutor(jobs) as pool,
    ):
        w = csv.writer(out)
        w.writerow(
            ["kind", "period", "symbol", "status", "bytes", "sha256", "verified"]
        )
        for i, row in enumerate(
            pool.map(retrieve, [(kind, key, check) for key in items]), 1
        ):
            w.writerow(row)
            counts[row[3]] = 1 + counts.get(row[3], 0)
            total += row[4]
            if i % 250 == 0 or i == len(items):
                out.flush()
                print(
                    kind,
                    i,
                    dict(sorted(counts.items())[:12]),
                    round(total / 2**20),
                    "MiB",
                    int(time.monotonic() - start),
                    "s",
                    flush=True,
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kind", nargs="+", choices=TYPES)
    p.add_argument("--jobs", type=int, default=5)
    p.add_argument("--top", type=int, default=36)
    p.add_argument(
        "--check", action="store_true", help="also fetch published SHA256 sidecars"
    )
    args = p.parse_args()
    for k in args.kind:
        download(k, args.jobs, args.top, args.check)
