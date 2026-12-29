"""Conditional agreement of the minute and five-minute premium archives.

Restrict to the pre-existing nonzero decisions. A comparison on that support
cannot measure the number of signals missed by the coarser series.
"""

from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
import io
import json
import shutil
import tempfile
from threading import Lock
from pathlib import Path
import urllib.error
import zipfile

import numpy as np
import pandas as pd

from rank_data import Account, candidates, D0
from public_data import T, SRC, CACHE, location
from quotes import fetch, sha
from market import csv
from panel import panel

HOME = CACHE / "premium_minutes"
DELTA = np.arange(3, 0, -1)[None, :]
MISSING = -99
MONTH = Lock()


def parse(path, day, monthly=False):
    first = pd.Timestamp(day, tz="UTC").value // 1000000
    with zipfile.ZipFile(path) as z:
        names = [name for name in z.namelist() if name.endswith(".csv")]
        assert len(names) == 1
        data = z.read(names[0])
    rows = pd.read_csv(
        io.BytesIO(data),
        header=None,
        skiprows=int(not data[:1].isdigit()),
        usecols=range(7),
    )
    if monthly:
        rows = rows[rows[0].between(first, first + 86399999)].copy()
    n = len(rows)
    rows = rows.drop_duplicates()
    diff = rows[0] - first
    assert (diff % 60000 == 0).all() and (diff // 60000).between(0, 1439).all()
    good = (rows[6] == rows[0] + 59999) & (rows[2] >= rows[[1, 4]].max(axis=1))
    good &= (rows[3] <= rows[[1, 4]].min(axis=1)) & np.isfinite(rows[[1, 2, 3, 4]]).all(
        axis=1
    )
    good &= ~rows[0].duplicated(keep=False)
    x = np.full(1440, np.nan)
    x[diff[good].to_numpy(dtype=np.int64) // 60000] = rows[4][good].to_numpy()
    return x, dict(
        rows=n,
        duplicate=n - len(rows),
        invalid=int((~good).sum()),
        available=int(np.isfinite(x).sum()),
    )


def retrieve(req, monthly=False):
    symbol, d = req
    day = str(D0 + timedelta(days=int(d)))
    pair = symbol.rstrip("@") + "USDT"
    _, url = location("premium1", day[:7] if monthly else day, pair)
    span = day[:7] if monthly else day
    dst = HOME / f"{symbol}-{span}.zip"
    src = dst.with_suffix(".json")
    rec = dict(symbol=symbol, day=day, url=url, status="ok", sha256="", bytes=0)
    try:
        if dst.is_file() and src.is_file():
            rec = json.loads(src.read_bytes())
            assert rec["url"] == url and sha(dst) == rec["sha256"]
            rec["day"] = day
        else:
            with tempfile.TemporaryDirectory(dir=HOME) as folder:
                path, digest, size = fetch(url, Path(folder), timeout=30)
                rec.update(sha256=digest, bytes=size)
                shutil.move(path, dst)
                src.write_text(json.dumps(rec))
        x, quality = parse(dst, day, monthly)
    except urllib.error.HTTPError as ex:
        if ex.code != 404:
            raise
        if not monthly:
            with MONTH:
                return retrieve(req, monthly=True)
        rec["status"] = "404"
        x = np.full(1440, np.nan)
        quality = dict(rows=0, duplicate=0, invalid=0, available=0)
    return rec | quality | dict(daily_missing=int(monthly)), x


def classify(vals):
    avg = vals.mean(axis=1)
    return np.where(
        np.isfinite(avg), np.where(abs(avg) >= 0.003, -np.sign(avg), 0), MISSING
    ).astype(int)


def main():
    HOME.mkdir(exist_ok=True, parents=True)
    a = Account()
    x = candidates(a)
    refs = panel("premium").ravel()[
        x.row.to_numpy()[:, None] * 288 + x.slot.to_numpy()[:, None] * 3 - DELTA
    ]
    assert np.array_equal(classify(refs), x.signed)
    x["archive_day"] = x.day - (x.slot == 0).astype(int)
    offsets = (x.slot.to_numpy()[:, None] * 15 - 5 * DELTA + 4) % 1440
    keys = list(zip(x.symbol, x.archive_day))
    tasks = sorted(set(keys))
    missing = (len(x), 3)
    current = np.full(missing, np.nan)
    stale = np.full(missing, np.nan)
    sources = []
    grouped = x.groupby(["symbol", "archive_day"]).indices
    print(len(tasks), "contract-days", len(x), "observations", flush=True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        for i, (k, (r, vals)) in enumerate(zip(tasks, pool.map(retrieve, tasks)), 1):
            idx = grouped[k]
            current[idx] = vals[offsets[idx]]
            stale[idx] = vals[offsets[idx] - 1]
            sources.append(r | {"signals": len(idx)})
            if i % 25 == 0 or i == len(tasks):
                print(i, k, r["status"], flush=True)
    csv(pd.DataFrame(sources), SRC / "premium_minute_days.csv.gz")
    last = current.copy()
    last[:, -1] = stale[:, -1]
    result = x[
        ["event", "symbol", "day", "rank", "slot", "signed", "archive_day"]
    ].copy()
    result["reference_bp"] = refs.mean(axis=1) * 1e4
    for label, series in [
        ("aligned", current),
        ("last_early", last),
        ("all_early", stale),
    ]:
        result[label] = classify(series)
        result[label + "_bp"] = series.mean(axis=1) * 1e4
        result[label + "_different"] = (np.abs(series - refs) > 1e-10).sum(axis=1)
        result[label + "_missing"] = (~np.isfinite(series)).sum(axis=1)
        ok = result[label] != MISSING
        print(
            label,
            "known",
            ok.sum(),
            "different",
            ((result[label] != x.signed) & ok).sum(),
            "reversed",
            (result[label] == -x.signed).sum(),
            "mismatch bars",
            result[label + "_different"].sum(),
            "missing bars",
            result[label + "_missing"].sum(),
        )
    csv(result, T / "premium_minute_signals.csv.gz")


if __name__ == "__main__":
    main()
