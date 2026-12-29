"""Public pair sources. No signed endpoints. Bitfinex response order preserved."""

from __future__ import annotations

import argparse
import json
import shutil
import time
import urllib.parse
from bfarchive import request as public_request
import pandas as pd

from market import csv
from public_data import CACHE, SRC, acquire, tags, fees, sha

MAJORS = ("BTC", "ETH", "LTC", "XRP")
COINS = (*MAJORS, "XMR", "NEO")
BF = CACHE / "spread"
AUDITS = {
    "default": (1420102917000, 1591002117000, None),
    "explicit": (1420102917000, 1591002117000, 10000),
    "selection": (1577836800000, 1590883200000, None),
    "all_selection": (1577836800000, 1590883200000, 10000),
}


def request(c, section):
    start, stop, limit = AUDITS[section]
    args = {"start": start, "end": stop, "sort": 1}
    if limit is not None:
        args["limit"] = limit
    url = (
        f"https://api-pub.bitfinex.com/v2/candles/trade:1D:t{c}USD/hist?"
        + urllib.parse.urlencode(args)
    )
    f = BF / f"{section}_{c}.json"
    if not f.exists():
        BF.mkdir(parents=True, exist_ok=True)
        body, data = public_request(url)
        assert data and all(len(e) == 6 for e in data)
        f.write_bytes(body)
    row = json.loads(f.read_bytes())
    t = [r[0] for r in row]
    assert t == sorted(set(t)) and min(t) >= start and max(t) <= stop
    assert all(r[4] <= r[2] <= r[3] and r[2] > 0 and r[5] >= 0 for r in row)
    return dict(
        asset=c,
        section=section,
        start_ms=start,
        end_ms=stop,
        limit=limit,
        count=len(row),
        first=t[0],
        last=t[-1],
        url=url,
        bytes=f.stat().st_size,
        sha256=sha(f),
    )


def bitfinex():
    facts = []
    for label in AUDITS:
        for c in MAJORS:
            x = request(c, label)
            print(label, c, x["count"], x["first"], x["last"], flush=True)
            facts.append(x)
    csv(pd.DataFrame(facts), SRC / "spread_days.csv")


def futures():
    facts = []
    for c in COINS:
        sym = c + "USDT"
        for kind in ("m1", "mark1", "fund"):
            for tag in tags(kind):
                if tag < "2020-12":
                    continue
                while shutil.disk_usage(CACHE).free < 1_450_000_000:
                    time.sleep(20)
                facts.append(acquire(kind, sym, tag))
            print(c, kind, len(facts), flush=True)
        facts.extend(fees(sym, False))
    x = pd.DataFrame(facts)
    assert not x.duplicated(["kind", "symbol", "tag"]).any()
    assert x["bytes"].gt(0).all() and len(x[x.kind == "m1"]) == 6 * 72
    csv(x, SRC / "spread_markets.csv.gz")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("sources", nargs="+", choices=["bitfinex", "futures"])
    for step in cli.parse_args().sources:
        (bitfinex if step == "bitfinex" else futures)()
