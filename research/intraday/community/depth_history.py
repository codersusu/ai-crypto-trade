"""Independent historical level-5 feed for the three markets.

Take the last public observation at or before each grid cutoff. Retain both
the vendor's local clock and exchange-only counterfactuals, never merge
distinct clocks for the primary sample. No credentials or private endpoints.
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

from pulse import FIELDS, SYMS
from quotes import CACHE, epoch_ms, fetch, sha

DATA = CACHE / "depth_history"
ROOT = "https://datasets.tardis.dev/v1/"
COLUMNS = ["exchange", "symbol", "timestamp", "local_timestamp"] + [
    f"{side}[{idx}].{key}"
    for idx in range(5)
    for side in ("asks", "bids")
    for key in ("price", "amount")
]
INDEX = [2, 3] + [
    4 + idx * 4 + side + pos for side in (2, 0) for idx in range(5) for pos in (0, 1)
]
assert len(INDEX) == len(FIELDS) - 3


def path(sym, day):
    return DATA / f"{sym.replace(':', '-')}_{day}"


def sample(sym, day, raw):
    cut = epoch_ms(day) * 1000 + np.arange(1440) * 60_000_000 + 2_000_000
    chosen = np.zeros((2, len(cut), len(INDEX)))
    n = 0
    bad = 0
    prior = np.zeros(2, dtype=np.int64)
    reversals = np.zeros(2, dtype=np.int64)
    min_stamp = np.zeros(2, dtype=np.int64)
    for frame in pd.read_csv(raw, compression="gzip", chunksize=100_000):
        assert frame.columns.tolist() == COLUMNS
        assert (frame.symbol == sym).all()
        a = frame.iloc[:, INDEX].to_numpy(dtype=float)
        if not n:
            min_stamp = a[0, :2].astype("i8")
        n += len(a)
        assert np.isfinite(a[:, :2]).all()
        bad += int(np.sum(~np.isfinite(a).all(1) | (a[:, 2:] <= 0).any(1)))
        for j in (0, 1):
            t = a[:, j].astype(np.int64)
            rev = int(np.sum(np.diff(t, prepend=prior[j]) < 0))
            reversals[j] += rev
            prior[j] = t[-1]
            order = np.argsort(t, kind="stable") if rev else np.arange(len(t))
            idx = np.searchsorted(t[order], cut, "right") - 1
            hold = order[np.maximum(idx, 0)]
            update = (idx >= 0) & (t[hold] >= chosen[j, :, j])
            chosen[j, update] = a[hold[update]]
    if not n or not (chosen[:, 1:, :2] > 0).any():
        raise ValueError(f"{sym} {day} blank")
    assert (chosen[0, :, 0] <= cut).all() and (chosen[1, :, 1] <= cut).all()
    return chosen, dict(
        rows=n,
        incomplete=bad,
        server_reversed=int(reversals[0]),
        local_reversed=int(reversals[1]),
        first_server=int(min_stamp[0]),
        first_local=int(min_stamp[1]),
        last_server=int(prior[0]),
        last_local=int(prior[1]),
    )


def get(sym, day):
    target = path(sym, day)
    stamp = target.with_suffix(".json")
    out = target.with_suffix(".npz")
    parser = sha(Path(__file__))
    if stamp.exists() and out.exists():
        r = json.loads(stamp.read_text())
        if r["parser"] == parser and r["parsed"] == sha(out):
            return r
    ex = "bitfinex-derivatives" if ":" in sym else "binance-futures"
    url = ROOT + f"{ex}/book_snapshot_5/{day:%Y/%m/%d}/{sym.replace(':', '-')}.csv.gz"
    with tempfile.TemporaryDirectory(dir=CACHE) as temp:
        raw, digest, size = fetch(url, Path(temp), False)
        values, record = sample(sym, day, raw)
    np.savez_compressed(out, snap=values)
    receipt = dict(
        day=str(day),
        symbol=sym,
        venue=ex,
        **record,
        bytes=size,
        sha256=digest,
        url=url,
        parser=parser,
        parsed=sha(out),
    )
    stamp.write_text(json.dumps(receipt))
    return receipt


def days():
    return [date(2026, m, 1) for m in range(1, 12)]


def run(n):
    DATA.mkdir(parents=True, exist_ok=True)
    failed = []
    for d in days()[:n]:
        for s in SYMS:
            before = time.monotonic()
            try:
                v = get(s, d)
            except Exception as exc:
                print("failure", s, d, repr(exc)[:180], flush=True)
                failed.append([s, str(d)])
                if len(failed) >= 4 or isinstance(exc, AssertionError):
                    raise
                continue
            print(
                d,
                s,
                v["rows"],
                v["incomplete"],
                v["server_reversed"],
                v["local_reversed"],
                round(time.monotonic() - before, 1),
                flush=True,
            )
    if failed:
        raise SystemExit(str(failed))


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--months", type=int, default=11, choices=range(1, 12))
    run(arg.parse_args().months)
