"""Audit only the three compromised BBO dates. Supplement simulations stay separate."""

from __future__ import annotations

import argparse
from datetime import date
import json
from pathlib import Path
import shutil
import tempfile
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd
from market import csv
from quotes import (
    compile_tool,
    fetch,
    runscan,
    epoch_ms,
    ROOT,
    sha,
    stem,
    arrays,
    store,
    HISTORY,
)
from public_data import SRC, CACHE
from rank_data import SEC

DAMAGED = [
    ("CFX", date(2024, 2, 28), 18 * 3600, "exit"),
    ("NEAR", date(2024, 1, 3), 12 * 3600 + 900, "entry"),
    ("ADA", date(2024, 1, 3), 12 * 3600 + 900, "entry"),
]
BASE = CACHE / "rank_bbo_month"


def package(s, d):
    sym = s + "USDT"
    m = str(d)[:7]
    name = f"{sym}-bookTicker-{m}.zip"
    url = HISTORY + f"monthly/bookTicker/{sym}/{name}"
    prefix = BASE / f"{s}_{d}"
    out = prefix.with_suffix(".zst")
    meta = prefix.with_suffix(".json")
    parser = sha(ROOT / "bookscan.cpp")
    if meta.exists() and out.exists():
        r = json.loads(meta.read_bytes())
        if r["derived"] == sha(out) and r["parser"] == parser and r["url"] == url:
            return out, r
    with urlopen(Request(url, method="HEAD"), timeout=45) as f:
        estimate = int(f.headers.get("Content-Length", 0))
    assert (
        0 < estimate < 1_500_000_000
        and shutil.disk_usage(CACHE).free > estimate + 1_500_000_000
    )
    with tempfile.TemporaryDirectory(dir=BASE) as folder:
        f, dg, length = fetch(url, Path(folder))
        assert estimate == length
        x = runscan(compile_tool("bookscan"), f, [epoch_ms(d), 0], False)
        stats = dict(
            zip(
                ("messages", "accepted", "invalid", "reversals", "repeats", "outside"),
                map(int, x.stderr.split()),
                strict=True,
            )
        )
    packed, a, _ = store(x.stdout)
    assert a.shape == (1440, 62, 6)
    out.write_bytes(packed)
    rec = dict(
        symbol=s,
        day=str(d),
        url=url,
        bytes=length,
        sha256=dg,
        parser=parser,
        derived=sha(out),
        **stats,
    )
    meta.write_text(json.dumps(rec))
    return out, rec


def seconds(x):
    return x[:, [0, *range(3, 62)]].reshape(SEC, 6)


def evaluate_archives(s, d, f):
    original = stem("um", d, s + "USDT").with_suffix(".zst")
    a = seconds(arrays(original)[0])
    b = seconds(arrays(f)[0])
    target = epoch_ms(d) * 1000 + np.arange(SEC) * 1_000_000
    x = (a[:, 0] > 0) & (target - a[:, 0] <= 5e6)
    y = (b[:, 0] > 0) & (target - b[:, 0] <= 5e6)
    assert np.all(a[:, 0] <= target) and np.all(b[:, 0] <= target)
    return dict(
        seconds=SEC,
        daily_fresh=x.sum(),
        monthly_fresh=y.sum(),
        both=(x & y).sum(),
        same_clock=np.all(a[:, :2] == b[:, :2], axis=1).sum(),
        same_price=np.all(a[:, [2, 4]] == b[:, [2, 4]], axis=1).sum(),
        same_depth=np.all(a[:, [3, 5]] == b[:, [3, 5]], axis=1).sum(),
        restored=(~x & y).sum(),
        lost=(x & ~y).sum(),
    )


def download():
    BASE.mkdir(parents=True, exist_ok=True)
    records = []
    for s, d, _, _ in DAMAGED:
        f, rec = package(s, d)
        checked = evaluate_archives(s, d, f)
        records.append(dict(**rec, **checked))
        print(
            s,
            d,
            "fresh",
            checked["daily_fresh"],
            checked["monthly_fresh"],
            "new",
            checked["restored"],
            flush=True,
        )
    csv(pd.DataFrame(records), SRC / "rank_quote_month.csv")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--collect", action="store_true", required=True)
    cli.parse_args()
    download()
