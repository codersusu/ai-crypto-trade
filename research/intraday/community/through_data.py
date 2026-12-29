"""ETHUSDC raw trade volume that could support a posted limit order.

All minutes, both directions, no signal or historical P/L filter. The first
eligible crossing interval is determined for every previous-minute close.
"""

from __future__ import annotations

import argparse
from datetime import date
import json
from pathlib import Path
import shutil
import tempfile
import time
import urllib.request

import numpy as np
import pandas as pd

from quotes import CACHE, ROOT, D1, HISTORY, epoch_ms, compile_tool, fetch, runscan, sha
from post_model import price_units
from bars import single
from market import csv
from public_data import monthdays, SRC

STORE = CACHE / "through"
COIN = "ETHUSDC"
START = date(2025, 4, 1)
FIELDS = (
    "rows skips pre post first_id last_id excluded_rpi at_arrival rpi_field".split()
)
TOL = np.array([1.0e-7] * 5 + [1.0e-4, 0.0, 1.0e-7, 1.0e-4])


def resting(closes):
    x = np.where(np.isfinite(closes), closes, 0.0)
    table = np.zeros((len(x), 2, 4), "<i8")
    table[:, :, 1] = 57000
    for i, side in enumerate((1, -1)):
        table[:, i, 0] = price_units(x, np.full(len(x), side, dtype="i8"), 100)
    return table


def scan(archive, folder, base, prices):
    file = folder / "limits.bin"
    prices.tofile(file)
    n = len(prices)
    result = runscan(compile_tool("throughscan"), archive, [base, n, file], False)
    meta = dict(zip(FIELDS, map(int, result.stderr.split()), strict=True))
    assert meta["last_id"] - meta["first_id"] + 1 >= meta["rows"] > 0
    table = np.frombuffer(result.stdout, "<i8", count=8 * n).reshape(n, 2, 4)
    bars = np.frombuffer(result.stdout, "<f8", offset=table.nbytes).reshape(n, 9)
    assert np.array_equal(table[:, :, 0], prices[:, :, 0])
    assert np.all(table[:, :, 1] > 2000) and np.all(table[:, :, 1] <= 57000)
    assert np.all(table[:, :, 3] >= table[:, :, 2]) and np.all(table[:, :, 2] >= 0)
    assert np.array_equal(table[:, :, 1] == 57000, table[:, :, 2] == 0)
    assert bars[:, 6].sum() + meta["pre"] + meta["post"] == meta["rows"]
    return table, bars, meta


def save(tag, small=False):
    key = STORE / tag
    info = key.with_suffix(".json")
    target = key.with_suffix(".npz")
    stamp = sha(ROOT / "throughscan.cpp")
    if info.exists():
        r = json.loads(info.read_bytes())
        assert r["scanner"] == stamp and sha(target) == r["digest"]
        return r
    base = pd.Period(tag, freq="M")
    url = f"{HISTORY}monthly/trades/{COIN}/{COIN}-trades-{tag}.zip"
    with urllib.request.urlopen(
        urllib.request.Request(url, method="HEAD"), timeout=45
    ) as f:
        size = int(f.headers["Content-Length"])
    reserve = 1_900_000_000 if small else 2_100_000_000
    if shutil.disk_usage(CACHE).free < size + reserve:
        raise RuntimeError(f"disk reserve for {tag}, need {size + reserve}")
    k, _ = single("m1", COIN, tag)
    prev = single("m1", COIN, str(base - 1))[0][-1, 3]
    prices = resting(np.r_[prev, k[:-1, 3]])
    with tempfile.TemporaryDirectory(dir=CACHE) as td:
        folder = Path(td)
        archive, digest, n = fetch(url, folder, timeout=260)
        assert n == size
        p, bars, scan_meta = scan(
            archive, folder, epoch_ms(base.start_time.date()), prices
        )
    valid = np.isfinite(k).all(axis=1)
    active = valid & (bars[:, 4] > 0) & (k[:, 4] > 0)
    delta = np.abs(k[active] - bars[active])
    gap = delta > TOL
    assert np.all(p[:, :, 0] < np.iinfo("i4").max)
    np.savez_compressed(
        target,
        limits=p[:, :, 0].astype("<i4"),
        ms=p[:, :, 1].astype("<u2"),
        lots=p[:, :, 2:],
    )
    r = dict(
        symbol=COIN,
        month=tag,
        url=url,
        bytes=n,
        sha256=digest,
        scanner=stamp,
        digest=sha(target),
        **scan_meta,
        minutes=len(k),
        valid=int(valid.sum()),
        active=int(active.sum()),
        inconsistent_activity=int((valid & ((bars[:, 4] > 0) != (k[:, 4] > 0))).sum()),
        diff_bars=int(gap.any(1).sum()),
        diff_price=int(gap[:, :4].any(1).sum()),
        diff_count=int(gap[:, 6].sum()),
        diff_volume=int(gap[:, 4].sum()),
        diff_buy_volume=int(gap[:, 7].sum()),
        max_close_bp=float(np.max(1.0e4 * delta[:, 3] / k[active, 3])),
        buy_hits=int((p[:, 0, 1] < 57000).sum()),
        sell_hits=int((p[:, 1, 1] < 57000).sum()),
    )
    info.write_text(json.dumps(r))
    return r


def load():
    items = []
    for tag in monthdays(START, D1):
        key = STORE / tag
        report = json.loads(key.with_suffix(".json").read_bytes())
        path = key.with_suffix(".npz")
        assert (
            sha(path) == report["digest"]
            and sha(ROOT / "throughscan.cpp") == report["scanner"]
        )
        with np.load(path) as f:
            items.append(
                np.concatenate(
                    [f["limits"][:, :, None], f["ms"][:, :, None], f["lots"]], axis=2
                )
            )
    x = np.concatenate(items)
    assert x.shape == ((D1 - START).days * 1440, 2, 4) and x.dtype == np.dtype("i8")
    return x


def main(probe):
    STORE.mkdir(exist_ok=True, parents=True)
    records = []
    for tag in monthdays(START, D1):
        t = time.monotonic()
        r = save(tag, small=probe)
        records.append(r)
        print(
            tag,
            r["rows"],
            r["diff_bars"],
            r["diff_volume"],
            r["rpi_field"],
            round(time.monotonic() - t, 1),
            flush=True,
        )
        if probe:
            return
    assert len(records) == 20
    csv(pd.DataFrame(records), SRC / "through_archives.csv")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--probe", action="store_true")
    main(cli.parse_args().probe)
