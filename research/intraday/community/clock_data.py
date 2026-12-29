"""Reduce three ten-second intervals per quarter, sharing temporary public downloads."""

from __future__ import annotations

import argparse
from datetime import date
import json
from pathlib import Path
import shutil
import tempfile
import time

import numpy as np
import pandas as pd

from quotes import CACHE, ROOT, ANCHORS, epoch_ms, sha, compile_tool, runscan, fetch
from public_data import monthdays, D1, SRC
from market import csv
import tape

OUT = CACHE / "clock"
FIRST = date(2024, 5, 1)
EVAL = date(2024, 11, 1)
TAGS = monthdays(FIRST, D1)


def files(s, tag):
    b = OUT / (s + "_" + tag)
    return b.with_suffix(".npz"), b.with_suffix(".json")


def verify(a, sec):
    assert a.shape == (len(sec) // 900, 3, 7)
    assert (
        np.isfinite(a).all()
        and (a >= 0).all()
        and (a[:, :, 5] <= a[:, :, 4] + 1e-8).all()
    )
    for i, offset in enumerate((0, 300, 890)):
        x = a[:, i]
        material = x[:, 6] > 0
        stamps = np.arange(len(x)) * 900
        bars = sec.reshape(-1, 900, 5)[:, offset : offset + 10]
        np.testing.assert_array_equal(material, (bars[:, :, 0] > 0).any(1))
        for col, price in ((0, 0), (1, 3)):
            ms = x[material, col]
            assert ((ms >= offset * 1000) & (ms < (offset + 10) * 1000)).all()
            j = stamps[material] + ms.astype("i8") // 1000
            np.testing.assert_allclose(
                x[material, col + 2], sec[j, price] / 1e4, rtol=0, atol=1.0e-7
            )


def acquire(s, tag, source="auto", parallel=False):
    d = date.fromisoformat(tag + "-01")
    out, stamp = files(s, tag)
    bn = tape.stem(s, tag).with_suffix(".json")
    parser = sha(ROOT / "clockscan.cpp")
    if stamp.exists() and out.exists() and bn.exists():
        rec = json.loads(stamp.read_bytes())
        if (
            rec["parser"] == parser
            and rec["sha256"] == sha(out)
            and rec["tape"] == sha(bn)
        ):
            return rec
    binary = compile_tool("clockscan")
    blocks = []
    sizes = []

    def inspect(raw, day, n):
        z = runscan(binary, raw, [epoch_ms(day), n], False)
        x = np.frombuffer(z.stdout, dtype="<f8").reshape(96 * n, 3, 7)
        blocks.append(x)
        sizes.append(int(z.stderr))

    if source == "auto":
        source = "monthly" if shutil.disk_usage(CACHE).free > 3_700_000_000 else "daily"
    if (
        not bn.exists()
        and tape.stem(s, (pd.Timestamp(d) - pd.DateOffset(months=2)).strftime("%Y-%m"))
        .with_suffix(".json")
        .exists()
    ):
        # A concurrent chronological scan may be approaching; avoid overlapping writes.
        if parallel:
            raise RuntimeError("wait for chronological worker before continuing")
    info = tape.get_month(s, d, source, inspect_archive=inspect)
    if not blocks:
        # A prior run may already have the compressed tape, without the signed subwindows.
        for item in info["raw"]:
            name = item["period"]
            day = date.fromisoformat(name if len(name) > 7 else name + "-01")
            with tempfile.TemporaryDirectory(dir=CACHE) as tmp:
                raw, digest, size = fetch(item["url"], Path(tmp), timeout=200)
                assert digest == item["sha256"] and size == item["bytes"]
                inspect(raw, day, 1 if len(name) > 7 else info["days"])
    assert sizes == [x["rows"] for x in info["raw"]]
    result = np.concatenate(blocks)
    verify(result, tape.load(s, tag))
    np.savez_compressed(out, windows=result)
    rec = dict(
        symbol=s,
        tag=tag,
        days=info["days"],
        rows=sum(sizes),
        sha256=sha(out),
        tape=sha(bn),
        parser=parser,
        windows=len(result),
        missing=int((result[:, :, 6] == 0).sum()),
    )
    stamp.write_text(json.dumps(rec))
    return rec


def run(source="auto", count=None, parallel=False):
    OUT.mkdir(exist_ok=True, parents=True)
    tape.OUT.mkdir(exist_ok=True, parents=True)
    records = []
    for tag in TAGS[::-1][:count]:
        for s in ANCHORS:
            t = time.monotonic()
            rec = acquire(s, tag, source, parallel)
            records.append(rec)
            print(
                tag,
                s,
                rec["rows"],
                rec["missing"],
                round(time.monotonic() - t, 1),
                flush=True,
            )
    if count is None:
        csv(pd.DataFrame(records), SRC / "clock_sources.csv")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", choices=["auto", "monthly", "daily"], default="auto")
    p.add_argument("--months", type=int)
    p.add_argument(
        "--parallel",
        action="store_true",
        help="Stop before conflicting with the forward chronological downloader",
    )
    args = p.parse_args()
    run(args.source, args.months, args.parallel)
