"""Replay the source partition recorded by market.py, independent of free space.

By default, audit existing cached files and their public source receipts.
With --download, retrieve only missing months. A mismatching completed cache
or changed vendor checksum is an error. This tool never sends orders.
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from datetime import date

import json
from pathlib import Path
from quotes import ANCHORS, D0, D1, ROOT, cal, sha
import tape


def expected(s, period):
    left, right = (D0, D1) if period == "history" else (D1, tape.HOLD_STOP)
    file = (
        ROOT
        / "sources"
        / (("" if period == "history" else "dec_") + s[:3].lower() + "_aggregates.csv")
    )
    grouped = defaultdict(list)
    with file.open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            assert r["symbol"] == s and r["url"].startswith(
                "https://data.binance.vision/"
            )
            grouped[r["period"][:7]].append(r)
    calendar = defaultdict(list)
    for d in cal(left, right):
        calendar[str(d)[:7]].append(str(d))
    if grouped.keys() != calendar.keys():
        raise ValueError((s, period, "calendar"))
    for m, days in calendar.items():
        all_rows = grouped[m]
        ids = [r["period"] for r in all_rows]
        if ids == days:
            kind = "daily"
        elif ids == [m] and period == "history":
            kind = "monthly"
        else:
            raise ValueError((s, m, "missing or duplicate days"))
        yield m, kind, all_rows


def same_files(items):
    return [
        (x["period"], x["url"], x["sha256"], int(x["bytes"]), int(x["rows"]))
        for x in items
    ]


def check(s, period, download):
    count = events = volume = 0
    parser = sha(ROOT / "tapescan.cpp")
    for month, kind, records in expected(s, period):
        stem = tape.stem(s, month)
        fn = stem.with_suffix(".json")
        if fn.exists():
            result = json.loads(fn.read_text())
            if (
                same_files(result["raw"]) != same_files(records)
                or result["parser"] != parser
            ):
                raise ValueError(f"{s} {month} conflicting source or parser")
        exists = all(
            stem.with_suffix(ext).exists() for ext in (".json", ".zst", ".npz")
        )
        if not exists:
            if not download:
                raise FileNotFoundError(f"{s} {month} missing derived files")
            result = tape.get_month(s, date.fromisoformat(month + "-01"), kind)
        for ext, field in [(".zst", "sec"), (".npz", "minute")]:
            if sha(stem.with_suffix(ext)) != result[field]:
                raise ValueError(f"{s} {month} {ext} checksum")
        if same_files(result["raw"]) != same_files(records):
            raise ValueError(f"{s} {month} vendor data changed")
        count += len(records)
        events += sum(int(r["rows"]) for r in records)
        volume += sum(int(r["bytes"]) for r in records)
    print(
        s,
        period,
        count,
        "archives",
        events,
        "trades",
        volume,
        "compressed bytes",
        flush=True,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("period", choices=["history", "december"])
    cli.add_argument("--symbol", choices=ANCHORS, nargs="+", default=ANCHORS)
    cli.add_argument("--download", action="store_true")
    args = cli.parse_args()
    if args.download:
        Path(tape.OUT).mkdir(exist_ok=True, parents=True)
    for s in args.symbol:
        check(s, args.period, args.download)
