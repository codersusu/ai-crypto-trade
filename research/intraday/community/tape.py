"""Reconcile printed USD-M aggregate trades. Compress observed seconds losslessly.

Do not fill suspended seconds: repeated close in the codec is undone using
a separate existence bitmap. Volume capacity is floored to whole quote USDT.
"""

from __future__ import annotations

import argparse
import calendar
from datetime import date
import io
import json
from pathlib import Path
import shutil
import tempfile
import time
import numpy as np
import zstandard as zstd

from quotes import (
    HISTORY,
    ANCHORS,
    CACHE,
    ROOT,
    sha,
    cal,
    epoch_ms,
    compile_tool,
    fetch,
    runscan,
    D0,
    D1,
)

OUT = CACHE / "tape"
HOLD_STOP = date(2026, 12, 28)
KEYS = "rows invalid pre post print_gaps aggregate_gaps reverse duplicates reverse_id a0 a1 first last minstep".split()
SCALE = 10000


def compress(a):
    active = a[:, 0] > 0
    tick = max(1, int(np.gcd.reduce(a[:, :4].ravel())))
    values = a[:, :4] // tick
    if not np.all(active):
        last = np.maximum.accumulate(np.where(active, np.arange(len(a)) + 1, 0))
        values[~active] = np.r_[0, values[:, 3]][last[~active], None]
    # open minus prior close, then high, low and close relative to each open
    delta = values.copy()
    delta[1:, 0] -= values[:-1, 3]
    delta[:, 1:] -= values[:, 0, None]
    return np.concatenate(
        [
            np.array([tick], dtype="<i4").view("u1"),
            np.packbits(active),
            delta.T.copy().ravel().view("u1"),
            a[:, 4].copy().view("u1"),
        ]
    ).tobytes()


def restore(b):
    n = (len(b) - 4) * 8 // 161
    assert n % 86400 == 0 and 4 + n // 8 + n * 20 == len(b)
    units = int(np.frombuffer(b, dtype="<i4", count=1)[0])
    active = np.unpackbits(np.frombuffer(b, dtype="u1", count=n // 8, offset=4)).astype(
        bool
    )
    data = np.frombuffer(b, dtype="<i4", offset=4 + n // 8).reshape(5, n).T.copy()
    prior = np.cumsum(data[:, 0] + data[:, 3], dtype=np.int64)
    data[1:, 0] += prior[:-1].astype(np.int32)
    data[:, 1:4] += data[:, 0, None]
    data[:, :4] *= units
    data[~active, :4] = 0
    return data


def stem(s, tag):
    return OUT / (s + "_" + tag)


def load(s, tag):
    f = stem(s, tag).with_suffix(".zst")
    return restore(zstd.ZstdDecompressor().decompress(f.read_bytes()))


def get_month(s, d, source="monthly", *, inspect_archive=None):
    n = calendar.monthrange(d.year, d.month)[1]
    tag = d.strftime("%Y-%m")
    f = stem(s, tag)
    sec = f.with_suffix(".zst")
    minute = f.with_suffix(".npz")
    check = f.with_suffix(".json")
    stamp = sha(ROOT / "tapescan.cpp")
    if check.exists() and sec.exists() and minute.exists():
        row = json.loads(check.read_text())
        if (
            row["parser"] == stamp
            and row["sec"] == sha(sec)
            and row["minute"] == sha(minute)
        ):
            return row
    if d == D1:
        source = "daily"
        n = (HOLD_STOP - D1).days
    if source == "auto":
        source = "monthly" if shutil.disk_usage(CACHE).free > 2_600_000_000 else "daily"
    binary = compile_tool("tapescan")
    meta = []
    seconds = []
    minutes = []
    profiles = []
    dates = (
        [d] if source == "monthly" else list(cal(d, d.replace(day=n) + date.resolution))
    )
    total = n if len(dates) == 1 else 1
    for date0 in dates:
        name = date0.strftime("%Y-%m" if source == "monthly" else "%Y-%m-%d")
        url = HISTORY + f"{source}/aggTrades/{s}/{s}-aggTrades-{name}.zip"
        if shutil.disk_usage(CACHE).free < 850_000_000:
            raise RuntimeError("Reserve disk space")
        with tempfile.TemporaryDirectory(dir=CACHE) as tmp:
            raw, h, size = fetch(url, Path(tmp), timeout=165)
            z = runscan(binary, raw, [epoch_ms(date0), total], False)
            if inspect_archive is not None:
                inspect_archive(raw, date0, total)
        stats = dict(zip(KEYS, map(int, z.stderr.split()), strict=True))
        if (
            stats["invalid"]
            or stats["pre"]
            or stats["post"]
            or stats["duplicates"]
            or stats["reverse"]
            or stats["reverse_id"]
        ):
            print("review", name, s, stats, flush=True)
        meta.append(dict(symbol=s, period=name, sha256=h, bytes=size, **stats, url=url))
        a = np.frombuffer(z.stdout, dtype="<i4", count=total * 86400 * 5).reshape(-1, 5)
        v = np.frombuffer(
            z.stdout, dtype="<f8", count=total * 1440 * 14, offset=a.nbytes
        ).reshape(-1, 14)
        y = np.frombuffer(z.stdout, dtype="<f8", offset=a.nbytes + v.nbytes).reshape(
            total, 100
        )
        assert (a[:, 0] == 0).sum() < total * 86400
        assert np.all(a[:, 1] >= a[:, 0]) and np.all(a[:, 2] <= a[:, 0])
        assert np.all(a[:, 1] >= a[:, 3]) and np.all(a[:, 2] <= a[:, 3])
        assert (
            np.max(
                np.abs(v[:, 4].reshape(-1, 1440).sum(1) - y.sum(1))
                / np.maximum(1, y.sum(1))
            )
            < 1e-8
        )
        seconds.append(a)
        minutes.append(v)
        profiles.append(y)
    bar = np.concatenate(seconds)
    b = zstd.ZstdCompressor(level=5).compress(compress(bar))
    assert np.array_equal(bar, restore(zstd.ZstdDecompressor().decompress(b)))
    sec.write_bytes(b)
    with io.BytesIO() as data:
        np.savez_compressed(
            data, minute=np.concatenate(minutes), histogram=np.concatenate(profiles)
        )
        minute.write_bytes(data.getvalue())
    row = dict(
        raw=meta,
        parser=stamp,
        sec=sha(sec),
        minute=sha(minute),
        days=n,
        size=sec.stat().st_size + minute.stat().st_size,
    )
    check.write_text(json.dumps(row))
    return row


def run(period, source):
    OUT.mkdir(exist_ok=True, parents=True)
    ds = [d for d in cal(D0, D1) if d.day == 1] if period == "history" else [D1]
    failures = []
    for d in ds:
        for s in ANCHORS:
            start = time.monotonic()
            try:
                info = get_month(s, d, source)
            except (OSError, ValueError) as e:
                failures.append([str(d), s, str(e)])
                print("error", failures[-1], flush=True)
                if len(failures) >= 4:
                    break
                continue
            print(
                d,
                s,
                len(info["raw"]),
                sum(f["rows"] for f in info["raw"]),
                info["size"],
                round(time.monotonic() - start, 1),
                flush=True,
            )
        if len(failures) >= 4:
            break
    print("failures", failures, flush=True)
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("period", choices=["history", "december"])
    parser.add_argument(
        "--source", choices=["daily", "monthly", "auto"], default="auto"
    )
    args = parser.parse_args()
    run(args.period, args.source)
