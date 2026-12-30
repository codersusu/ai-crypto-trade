"""Compare live-selection logic with all historical decisions. No model inputs."""

import argparse
import csv
import gzip
from collections import defaultdict, deque
from datetime import date

from foundation import ROOT, F, encode, require, sha
from signals import route, select

ORIGINAL = ROOT.parent / "ny_pool"


def data(key, folder="sources"):
    path = ORIGINAL / folder / (key + ".csv.gz")
    with gzip.open(path, "rt", encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def check(generate=False):
    groups = defaultdict(list)
    ranges = {int(r["oid"]): float(r["ratio"]) for r in data("risk_day")}
    expected = {}
    for name in ("add_ledger", "later_ledger"):
        for r in data(name, "tables"):
            if (
                r["rule"] == "U_KEEP_range"
                and r["hours"] == "8"
                and r.get("case", "base") == "base"
            ):
                expected[r["date"]] = r["symbol"] + "USDT"
    # December's fallback ledger is public in short_core_ledger.
    for r in data("short_core_ledger", "tables"):
        if (
            r["rule"] == "U_KEEP_range"
            and r["hours"] == "8"
            and r["mode"] == "direction"
            and r["lag"] == "500"
            and r.get("case", "base") == "base"
        ):
            expected[r["date"]] = r["symbol"] + "USDT"
    for name in ("opens", "later_opens"):
        for r in data(name):
            groups[r["date"]].append(r)
    hist = deque(maxlen=F["memory"])
    mismatch = []
    stats = dict(major=0, fallback=0, cash=0)
    for day, rows in sorted(groups.items()):
        panel = [
            dict(
                symbol=r["symbol"] + "USDT",
                change=float(r["ret"]) if r["ret"] else None,
            )
            for r in rows
        ]
        pool = {v["symbol"]: v["change"] for v in panel}
        by = {a["symbol"]: b for a, b in zip(panel, rows)}
        pick = select(panel, hist)
        ratio = None
        if pick["alt"] and not pick["primary"]:
            q = by[pick["alt"]["symbol"]]
            ratio = float(q["ratio"]) if "ratio" in q else ranges.get(int(q["oid"]))
        signal, why = route(pick, ratio)
        got = signal["symbol"] if signal else None
        stats[why if signal else "cash"] += 1
        if got != expected.get(day):
            mismatch.append((day, got, expected.get(day), why))
        hist.append((date.fromisoformat(day), pool))
    require(
        len(groups) == 1561 and not mismatch,
        ("mismatches", len(groups), len(expected), mismatch[:10]),
    )
    # No account state in the seed. Old listings keep their distinct @ identity.
    content = encode(dict(source=F["source"], obs={str(d): v for d, v in hist}))
    print(
        len(groups),
        "weekdays",
        stats,
        "mismatches",
        len(mismatch),
        "seed",
        sha(content),
    )
    if generate:
        (ROOT / "warmup.json.gz").write_bytes(gzip.compress(content, mtime=0))
    else:
        require(
            gzip.decompress((ROOT / "warmup.json.gz").read_bytes()) == content,
            "seed integrity",
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--generate", action="store_true")
    check(p.parse_args().generate)
