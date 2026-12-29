"""Extend the two USDC tapes backwards without looking at any strategy returns."""

from __future__ import annotations

from datetime import date
import json
import time
import urllib.request
import pandas as pd

from public_data import RAW, SRC, FUND, monthdays, epoch_ms, acquire, sha
from market import csv
import tape

BASE = date(2024, 1, 1)
FIRST = date(2024, 1, 4)
JAN = date(2026, 1, 1)
COINS = ("BTC", "ETH")


def records(s):
    left = epoch_ms(BASE)
    end = epoch_ms(JAN)
    while left < end:
        path = RAW / f"orb_{s}_{left}.json"
        url = FUND + f"?symbol={s}&startTime={left}&endTime={end - 1}&limit=1000"
        if not path.exists():
            with urllib.request.urlopen(url, timeout=35) as f:
                data = f.read()
            if not isinstance(json.loads(data), list):
                raise ValueError("rates")
            path.write_bytes(data)
        y = json.loads(path.read_bytes())
        assert all(r["symbol"] == s and left <= r["fundingTime"] < end for r in y)
        yield dict(
            kind="funding_api",
            tag=str(left),
            symbol=s,
            bytes=path.stat().st_size,
            sha256=sha(path),
            url=url,
        )
        if len(y) < 1000:
            break
        left = y[-1]["fundingTime"] + 1


def extend():
    RAW.mkdir(exist_ok=True, parents=True)
    tape.OUT.mkdir(exist_ok=True, parents=True)
    meta = []
    tags = monthdays(BASE, JAN)
    for c in COINS:
        s = c + "USDC"
        meta.extend(records(s))
        for kind in ("m1", "mark1", "fund"):
            for tag in tags:
                meta.append(acquire(kind, s, tag))
            print(s, kind, len(meta), flush=True)
    for tag in tags:
        for c in COINS:
            s = c + "USDC"
            t = time.monotonic()
            a = tape.get_month(
                s,
                date.fromisoformat(tag + "-01"),
                "monthly" if tag == "2024-01" else "auto",
            )
            meta.extend(dict(kind="aggTrades", tag=y["period"], **y) for y in a["raw"])
            print(
                s,
                tag,
                sum(y["rows"] for y in a["raw"]),
                a["size"],
                round(time.monotonic() - t, 1),
                flush=True,
            )
    csv(pd.DataFrame(meta), SRC / "orb_sources.csv.gz")


if __name__ == "__main__":
    extend()
