"""Read-only public market archives. The extra December sample is always opt-in."""

from __future__ import annotations

import argparse
import io
import json
import sys
import time
import urllib.error
import urllib.request
import zipfile
import tempfile
from pathlib import Path
from datetime import date
import pandas as pd
from quotes import CACHE, V1, ROOT, D0, D1, ANCHORS, HISTORY, cal, sha, epoch_ms, fetch
from tape import HOLD_STOP

sys.path.insert(0, str(V1))
from archive import location  # noqa: E402

RAW = CACHE / "aux"
SPOT = "https://data.binance.vision/data/spot/"
FUND = "https://fapi.binance.com/fapi/v1/fundingRate"
WARM = date(2020, 9, 1)
SPOT_WARM = date(2018, 9, 1)
OI_START = date(2021, 12, 1)
T = ROOT / "tables"
SRC = ROOT / "sources"
COLS = "open high low close volume quote trades buy buy_quote".split()


def spec(kind, s, tag):
    name, url = location("m1" if kind == "spot" else kind, tag, s)
    if kind == "spot":
        url = url.replace(HISTORY, SPOT)
    elif name.exists() and name.with_suffix(".CHECKSUM").exists():
        return name, url
    return RAW / kind / name.name, url


def unpack(path):
    with zipfile.ZipFile(path) as z:
        names = [n for n in z.namelist() if n.endswith(".csv")]
        assert len(names) == 1
        return z.read(names[0])


def acquire(kind, s, tag):
    f, url = spec(kind, s, tag)
    check = f.with_suffix(".CHECKSUM")
    if not f.exists() or not check.exists():
        assert RAW in f.parents
        f.parent.mkdir(exist_ok=True, parents=True)
        try:
            with tempfile.TemporaryDirectory(dir=CACHE) as d:
                raw, dg, _ = fetch(url, Path(d))
                raw.replace(f)
                check.write_text(dg + "\n")
        except urllib.error.HTTPError as e:
            if e.code == 404 and kind == "oi":
                return dict(
                    kind=kind, tag=tag, symbol=s, bytes=0, url=url, sha256="absent"
                )
            raise
    dg = sha(f)
    if dg != check.read_text().split()[0]:
        raise ValueError(f"{f} hash")
    return dict(
        kind=kind, tag=tag, symbol=s, bytes=f.stat().st_size, url=url, sha256=dg
    )


def monthdays(left, right):
    return [d.isoformat()[:7] for d in cal(left, right) if d.day == 1]


def tags(kind, extra=False):
    if extra:
        return [d.isoformat() for d in cal(D1, HOLD_STOP)]
    if kind == "oi":
        return [d.isoformat() for d in cal(OI_START, D1)]
    start = {"spot": SPOT_WARM, "m1": WARM}.get(kind, D0)
    return monthdays(start, D1)


def fees(s, extra):
    name = "december" if extra else "history"
    left, right = (D1, HOLD_STOP) if extra else (D0, D1)
    start, stop = map(epoch_ms, (left, right))
    rows = []
    while start < stop:
        url = FUND + f"?symbol={s}&startTime={start}&endTime={stop - 1}&limit=1000"
        f = RAW / f"{s}_{name}_rates_{start}.json"
        if not f.exists():
            for n in range(4):
                try:
                    with urllib.request.urlopen(url, timeout=25) as r:
                        raw = r.read()
                    a = json.loads(raw)
                    assert isinstance(a, list)
                    f.write_bytes(raw)
                    break
                except (OSError, ValueError):
                    if n >= 3:
                        raise
                    time.sleep(2**n)
        a = json.loads(f.read_bytes())
        assert all(r["symbol"] == s and start <= r["fundingTime"] < stop for r in a)
        rows.append(
            dict(
                kind="funding_api",
                tag=str(start),
                symbol=s,
                bytes=f.stat().st_size,
                url=url,
                sha256=sha(f),
            )
        )
        if len(a) < 1000:
            break
        start = a[-1]["fundingTime"] + 1
    return rows


def funding(s, extra=False):
    name = "december" if extra else "history"
    files = list(RAW.glob(f"{s}_{name}_rates_*.json"))
    rows = sum([json.loads(f.read_bytes()) for f in sorted(files)], [])
    y = pd.DataFrame(rows).sort_values("fundingTime")
    y["api_mark"] = pd.to_numeric(y.markPrice, errors="coerce")
    y["rate"] = y.fundingRate.astype(float)
    y["sec"] = (y.fundingTime - epoch_ms(D0)) // 1000
    assert y.fundingTime.is_unique and y.sec.is_unique
    y["archive_status"] = "not_available"
    if not extra:
        rows = [
            pd.read_csv(io.BytesIO(unpack(spec("fund", s, tag)[0])))
            for tag in tags("fund")
        ]
        a = pd.concat(rows).rename(columns={"calc_time": "fundingTime"})
        assert a.fundingTime.is_unique
        y = y.drop(columns=["archive_status"]).merge(
            a, on="fundingTime", how="outer", indicator="archive_status"
        )
        y["archive_status"] = y.archive_status.astype(str)
    return y


def collect(extra):
    RAW.mkdir(exist_ok=True, parents=True)
    records = []
    for s in ANCHORS:
        records += fees(s, extra)
        for k in ("m1", "mark1", "oi", "spot", "fund"):
            if k == "spot" and s != "BTCUSDT" or k == "fund" and extra:
                continue
            start = time.monotonic()
            for tag in tags(k, extra):
                records.append(acquire(k, s, tag))
            print(k, s, len(records), round(time.monotonic() - start, 1), flush=True)
    name = "december" if extra else "history"
    pd.DataFrame(records).to_csv(
        SRC / f"archives_{name}.csv.gz",
        index=False,
        compression={"method": "gzip", "mtime": 0},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("period", choices=("history", "december"))
    args = p.parse_args()
    collect(args.period == "december")
