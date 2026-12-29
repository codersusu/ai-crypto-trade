"""Re-read the 355 already identified public trade samples with a receipt clock."""

from __future__ import annotations

import argparse
from datetime import date
import json
from pathlib import Path
import tempfile
import shutil
import time

import numpy as np
import pandas as pd
import zstandard as zstd

from quotes import CACHE, V1, ROOT, sha, epoch_ms, runscan, compile_tool, fetch
from public_data import SRC
from market import csv

OUT = CACHE / "arrivals"
MARKS = (0, 100, 400, 900, 1900, 9900, 61900, 121900, -1)
COLS = "records outside reversed invalid local_reverse negative pre100 over500 over2000 late".split()


def inspect(raw, day):
    q = runscan(compile_tool("arrivalscan"), raw, [epoch_ms(day)], True)
    fields = dict(zip(COLS, map(int, q.stderr.split()), strict=True))
    x = np.frombuffer(q.stdout, dtype="<f8").reshape(1440, len(MARKS), 9)
    assert (x >= 0).all() and np.isfinite(x).all()
    assert (
        x[:, -1, 6].sum() + fields["outside"] + fields["invalid"] == fields["records"]
    )
    assert np.all(np.diff(x[:, :, 6], axis=1) >= 0)
    assert x[:, -1, 6].sum() - x[:, 0, 6].sum() == fields["late"]
    return x, fields


def registry():
    x = pd.read_csv(SRC / "maker_flows.csv.gz")
    assert len(x) == 355 and not x.duplicated(["day", "symbol"]).any()
    assert x.day.nunique() == 71 and x.groupby("day").size().eq(5).all()
    return x


def name(day, symbol):
    return OUT / f"{day}_{symbol}"


def load(info):
    target = name(info.day, info.symbol).with_suffix(".zst")
    assert info.arrivals == sha(target) and info.scanner == sha(
        ROOT / "arrivalscan.cpp"
    )
    z = zstd.ZstdDecompressor().decompress(target.read_bytes())
    return np.frombuffer(z, "<f8").reshape(1440, len(MARKS), 9)


def save(item):
    d = date.fromisoformat(item.day)
    base = name(item.day, item.symbol)
    target = base.with_suffix(".zst")
    path = base.with_suffix(".json")
    stamp = sha(ROOT / "arrivalscan.cpp")
    if target.exists() and path.exists():
        r = json.loads(path.read_bytes())
        if (
            r["arrivals"] == sha(target)
            and r["sha256"] == item.sha256
            and r["scanner"] == stamp
        ):
            return r
    prior = V1 / "cache/book" / f"{item.day}_{item.symbol}_trades.csv.gz"
    if (
        not prior.is_file()
        and shutil.disk_usage(CACHE).free < 1_400_000_000 + item.bytes
    ):
        raise RuntimeError("disk reserve")
    with tempfile.TemporaryDirectory(dir=CACHE) as td:
        for attempt in range(4):
            raw, digest, size = fetch(item.url, Path(td), False, prior)
            if digest == item.sha256 and size == item.bytes:
                break
            print("digest retry", d, item.symbol, size, item.bytes, digest, flush=True)
            if attempt == 3 or prior.exists():
                raise ValueError(f"unmatched source {item.symbol} {d}")
            time.sleep(2**attempt)
        x, fields = inspect(raw, d)
    assert all(getattr(item, k) == fields[k] for k in COLS[:4])
    target.write_bytes(zstd.ZstdCompressor(level=3).compress(x))
    r = dict(
        day=item.day,
        symbol=item.symbol,
        provider=item.provider,
        group=item.group,
        step=item.step,
        sha256=item.sha256,
        snapshot=item.snapshot,
        scanner=stamp,
        **fields,
        arrivals=sha(target),
    )
    path.write_text(json.dumps(r))
    return r


def main(probe=False, anchor_until=None):
    OUT.mkdir(exist_ok=True, parents=True)
    data = registry()
    if anchor_until is not None:
        assert anchor_until.day == 1
        limit = anchor_until.isoformat()
        assert limit in set(data.day)
        data = data.loc[(data.provider != "td") | (data.day <= limit)]
    out = []
    for i, x in enumerate(data.itertuples(), 1):
        start = time.monotonic()
        q = save(x)
        out.append(q)
        if i % 20 == 0 or time.monotonic() - start > 0.5 or i == 1:
            print(
                i,
                x.day,
                x.symbol,
                q["records"],
                q["negative"],
                q["over2000"],
                round(time.monotonic() - start, 1),
                flush=True,
            )
        if probe:
            return
    csv(pd.DataFrame(out), SRC / "arrivals.csv.gz")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--probe", action="store_true")
    cli.add_argument(
        "--anchor-until",
        type=date.fromisoformat,
        help="Last primary-asset first day, inclusive",
    )
    args = cli.parse_args()
    main(args.probe, args.anchor_until)
