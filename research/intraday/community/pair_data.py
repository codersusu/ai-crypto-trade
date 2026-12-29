"""Replay each locally observable 2s snapshot from the same five-level samples."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import time
import numpy as np
import pandas as pd
import zstandard as zstd

from depth_history import COLUMNS, INDEX, path
from quotes import CACHE, epoch_ms, fetch, sha
from public_data import SRC
from market import csv

OUT = CACHE / "paired_venues"
SOURCE = SRC / "depth_history.csv"


def resample(raw, row):
    t0 = epoch_ms(pd.Timestamp(row.day).date()) * 1000
    cut = t0 + np.arange(43200) * 2_000_000
    chosen = np.zeros((len(cut), len(INDEX)))
    n = 0
    for frame in pd.read_csv(raw, compression="gzip", chunksize=100_000):
        assert frame.columns.tolist() == COLUMNS and (frame.symbol == row.symbol).all()
        a = frame.iloc[:, INDEX].to_numpy(dtype=float)
        stamp = a[:, 1].astype("i8")
        assert np.isfinite(a[:, :2]).all()
        n += len(a)
        order = (
            np.argsort(stamp, kind="stable")
            if (np.diff(stamp) < 0).any()
            else np.arange(len(a))
        )
        idx = np.searchsorted(stamp[order], cut, "right") - 1
        hold = order[np.maximum(idx, 0)]
        update = (idx >= 0) & (stamp[hold] >= chosen[:, 1])
        chosen[update] = a[hold[update]]
    assert n == row.rows and (chosen[:, 1] <= cut).all()
    ref = path(row.symbol, row.day).with_suffix(".npz")
    assert sha(ref) == row.parsed
    # Match the independent one-per-minute parser exactly at every common timestamp.
    with np.load(ref) as f:
        np.testing.assert_array_equal(chosen[1::30], f["snap"][1])
    return chosen


def files(symbol, day):
    q = OUT / f"{symbol.replace(':', '-')}_{day}"
    return q.with_suffix(".zst"), q.with_suffix(".json")


def load(symbol, day):
    raw, meta = files(symbol, day)
    r = json.loads(meta.read_bytes())
    assert r["derived"] == sha(raw) and r["parser"] == sha(Path(__file__))
    b = zstd.ZstdDecompressor().decompress(raw.read_bytes())
    return np.frombuffer(b, dtype="<f8").reshape(22, 43200).T


def collect(row):
    raw, meta = files(row.symbol, row.day)
    parser = sha(Path(__file__))
    if raw.exists() and meta.exists():
        r = json.loads(meta.read_bytes())
        if (
            r["derived"] == sha(raw)
            and r["parser"] == parser
            and r["sha256"] == row.sha256
        ):
            return r
    with tempfile.TemporaryDirectory(dir=CACHE) as tmp:
        for i in range(4):
            q, digest, n = fetch(row.url, Path(tmp), False)
            if digest == row.sha256 and n == row.bytes:
                break
            if i == 3:
                raise ValueError((row.symbol, row.day, "archive changed or truncated"))
            time.sleep(2**i)
        x = resample(q, row)
    raw.write_bytes(zstd.ZstdCompressor(level=7).compress(x.T.copy().tobytes()))
    r = dict(
        symbol=row.symbol,
        day=row.day,
        rows=row.rows,
        sha256=row.sha256,
        parser=parser,
        derived=sha(raw),
        snapshots=len(x),
        common_checks=len(x[1::30]),
    )
    meta.write_text(json.dumps(r))
    np.testing.assert_array_equal(load(row.symbol, row.day), x)
    return r


def run():
    OUT.mkdir(exist_ok=True, parents=True)
    records = []
    for row in pd.read_csv(SOURCE).itertuples(index=False):
        if row.symbol.endswith("USDC"):
            continue
        t = time.monotonic()
        records.append(collect(row))
        print(
            len(records),
            row.day,
            row.symbol,
            row.rows,
            round(time.monotonic() - t, 1),
            flush=True,
        )
    assert len(records) == 44
    csv(pd.DataFrame(records), SRC / "pair_data.csv")


if __name__ == "__main__":
    run()
