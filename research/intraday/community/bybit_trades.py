"""Independent Bybit execution for the predetermined opening-range rule.

Only full UTC days with a qualifying closed-bar signal require trade archives.
A delayed exit into an uncovered day is an error, never a free liquidation.
"""

from __future__ import annotations

import argparse
from datetime import date
import json
from pathlib import Path
import tempfile
import time

import numpy as np
import pandas as pd
import zstandard as zstd

from bybit_data import OUT, bars, BASE, COINS
from public_data import ROOT, D1, SRC, epoch_ms, sha, T
from quotes import compile_tool, fetch, runscan
from bars import collapse
from market import csv
from recipes import W
from venue_data import schedule
from orb_data import FIRST
import tape

NAMES = "rows rpi pre post reverse ties adjacent_duplicates rpi_col".split()


def scan(c, d):
    s = c + "USDT"
    url = f"https://public.bybit.com/trading/{s}/{s}{d}.csv.gz"
    stem = OUT / f"{c}_{d}"
    j = stem.with_suffix(".json")
    z = stem.with_suffix(".zst")
    src = sha(ROOT / "byscan.cpp")
    if j.exists() and z.exists():
        r = json.loads(j.read_bytes())
        if r["parser"] == src and r["digest"] == sha(z):
            return r
    with tempfile.TemporaryDirectory(dir=OUT) as tmp:
        path, digest, size = fetch(url, Path(tmp), False, timeout=165)
        data = runscan(compile_tool("byscan"), path, [epoch_ms(d) // 1000, s], True)
    rec = dict(zip(NAMES, map(int, data.stderr.split()), strict=True))
    assert rec["adjacent_duplicates"] == 0 and rec["rows"] > 0
    seconds = np.frombuffer(data.stdout, dtype="<i4", count=86400 * 5).reshape(-1, 5)
    m = np.frombuffer(data.stdout, dtype="<f8", offset=seconds.nbytes).reshape(1440, 8)
    assert int(m[:, 6].sum()) == rec["rows"] - rec["pre"] - rec["post"]
    assert np.all(seconds[:, 1] >= seconds[:, 0]) and np.all(
        seconds[:, 2] <= seconds[:, 0]
    )
    assert np.all(seconds[:, 1] >= seconds[:, 3]) and np.all(
        seconds[:, 2] <= seconds[:, 3]
    )
    z.write_bytes(
        zstd.ZstdCompressor(level=7).compress(m.tobytes() + tape.compress(seconds))
    )
    y, x = read(c, d)
    assert np.array_equal(y, m) and np.array_equal(x, seconds)
    r = dict(
        asset=c,
        day=str(d),
        url=url,
        bytes=size,
        sha256=digest,
        **rec,
        rpi_notional=m[:, 7].sum(),
        volume=m[:, 5].sum(),
        occupied=int((seconds[:, 0] > 0).sum()),
        parser=src,
        digest=sha(z),
    )
    j.write_text(json.dumps(r))
    return r


def read(c, d):
    data = zstd.ZstdDecompressor().decompress((OUT / f"{c}_{d}.zst").read_bytes())
    totals = np.frombuffer(data, dtype="<f8", count=1440 * 8).reshape(1440, 8)
    return totals, tape.restore(data[totals.nbytes :])


def book(x):
    origin = FIRST - date.resolution * (W // 1440)
    z = np.vstack((np.full((W - 1440, 9), np.nan), x))
    return schedule(collapse(z, 15), origin)


def compare(c, d, m, raw):
    traded = m[:, 4] > 0
    ref = raw[:, 4] > 0
    used = ref & traded
    diffs = np.abs(m[:, :6] - raw[:, :6])
    return dict(
        asset=c,
        day=str(d),
        both=int(used.sum()),
        only_tape=int((traded & ~ref).sum()),
        only_bar=int((ref & ~traded).sum()),
        **{
            k: int((used & (diffs[:, j] > th)).sum())
            for j, (k, th) in enumerate(
                zip(
                    ("open", "high", "low", "close", "volume", "quote"),
                    [1e-8] * 5 + [1e-4],
                )
            )
        },
        max_close_bp=np.max(np.abs(m[used, 3] / raw[used, 3] - 1) * 1e4, initial=0.0),
        absolute_quote=diffs[used, 5].sum(),
    )


def collect(coins, stop=D1, trial=False):
    OUT.mkdir(exist_ok=True, parents=True)
    records, stats = [], []
    if trial:
        for c in coins:
            for d in (FIRST, D1 - date.resolution):
                print(c, d, scan(c, d), flush=True)
        return
    for c in coins:
        x = bars(c, "m1", stop)
        dnums = np.unique((book(x).tickets[:, 0] // 1440).astype("i4"))
        print("needed", c, len(dnums), flush=True)
        for k, idx in enumerate(dnums):
            d = FIRST + date.resolution * int(idx)
            t = time.monotonic()
            for attempt in range(3):
                try:
                    row = scan(c, d)
                    break
                except ValueError as e:
                    if attempt == 2:
                        raise
                    print(c, d, "retry", e, flush=True)
                    time.sleep(2 ** (attempt + 1))
            records.append(row)
            m, _ = read(c, d)
            i = int((d - BASE).days) * 1440
            stats.append(compare(c, d, m, x[i : i + 1440]))
            if k % 10 == 0 or time.monotonic() - t > 1:
                print(
                    c,
                    k,
                    d,
                    row["rows"],
                    row["rpi"],
                    stats[-1]["close"],
                    round(time.monotonic() - t, 1),
                    flush=True,
                )
    if stop == D1 and set(coins) == set(COINS):
        csv(pd.DataFrame(records), SRC / "bybit_trades.csv.gz")
        csv(pd.DataFrame(stats), T / "orb_bybit_precision.csv.gz")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--coins", nargs="+", choices=COINS, default=COINS)
    p.add_argument("--stop", type=date.fromisoformat, default=D1)
    p.add_argument("--trial", action="store_true")
    args = p.parse_args()
    collect(args.coins, args.stop, args.trial)
