"""Independent Binance USD-M BBO windows for the fixed 318-day subsample."""

from __future__ import annotations

from datetime import timedelta
import shutil
import time
import urllib.error
import numpy as np
import pandas as pd

from rank_data import Account, candidates, targets, SEC
from quotes import (
    V0,
    VEND,
    D0,
    ROOT,
    compile_tool,
    get,
    arrays,
    epoch_ms,
    stem,
    sha,
    DELAYS,
)
from market import csv
from public_data import CACHE, SRC

OPEN = (V0 - D0).days + 2
STOP = (VEND - D0).days
assert STOP - OPEN == 318


def period(x):
    return x[(x.anchor >= OPEN * SEC) & (x.anchor < STOP * SEC - 5 * 3600)].copy()


def tasks(x):
    for s, d, idx in targets(x):
        assert OPEN <= d < STOP
        yield s, d, idx, D0 + timedelta(days=d), s.rstrip("@") + "USDT"


def download():
    a = Account()
    x = period(candidates(a))
    files = list(tasks(x))
    print("sample", len(x), x.day.nunique(), len(files), flush=True)
    label = {(row.symbol, row.day): row.rank for row in x.itertuples()}
    binary = compile_tool("bookscan")
    records = []
    for i, (s, d, idx, date, code) in enumerate(files, 1):
        assert shutil.disk_usage(CACHE).free > 1_500_000_000
        k = time.monotonic()
        rank = label.get((s, d), 0)
        try:
            row = get("um", date, code, rank, binary)
            status = "ok"
        except urllib.error.HTTPError as error:
            if error.code != 404:
                raise
            row = {
                "symbol": code,
                "day": str(date),
                "rank": rank,
                "messages": 0,
                "bytes": 0,
            }
            status = "absent"
        records.append(dict(identity=s, status=status, seconds=len(idx), **row))
        print(
            i,
            code,
            date,
            status,
            row["messages"],
            round(time.monotonic() - k, 1),
            flush=True,
        )
    csv(pd.DataFrame(records), SRC / "rank_quotes.csv.gz")


def grid(x, replacements=None):
    """Samples are for execution only. No quote is used in the signal or sizing."""
    receipt = pd.read_csv(SRC / "rank_quotes.csv.gz", keep_default_na=False).set_index(
        ["identity", "day"]
    )
    groups = {}
    for s, d, idx, date, code in tasks(x):
        audit = receipt.loc[(s, str(date))]
        assert audit.symbol == code and audit.seconds == len(idx)
        target = epoch_ms(date) * 1000 + idx * 1000000
        if audit.status == "ok":
            p = stem("um", date, code).with_suffix(".zst")
            assert audit.derived == sha(p) and audit.parser == sha(
                ROOT / "bookscan.cpp"
            )
            if replacements and (s, date) in replacements:
                p, digest = replacements[(s, date)]
                assert sha(p) == digest
            a, _ = arrays(p)
            slots = np.searchsorted(DELAYS, (idx % 60) * 1000)
            assert np.array_equal(DELAYS[slots], (idx % 60) * 1000)
            q = a[idx // 60, slots]
        else:
            assert audit.status == "absent"
            q = np.zeros((len(idx), 6))
        assert np.all(q[:, 0] <= target)
        good = (q[:, 0] > 0) & (target - q[:, 0] <= 5000000)
        q[~good] = 0.0
        assert (q[good, 4] > q[good, 2]).all()
        groups.setdefault(s, []).append((idx + d * SEC, q))
    return {
        s: (np.concatenate([t for t, q in seq]), np.concatenate([q for t, q in seq]))
        for s, seq in groups.items()
    }


if __name__ == "__main__":
    download()
