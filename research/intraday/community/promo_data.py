"""Public USDⓈ-M history for the effective-date commission diagnostic."""

from __future__ import annotations

import argparse
from datetime import date
import shutil
import time
import pandas as pd

from orb_data import COINS, FIRST, JAN
from public_data import SRC, CACHE, cal, acquire
from market import csv
import tape

MAIN = date(2024, 5, 5)
assert (MAIN - FIRST).days == 122 and (JAN - MAIN).days == 606


def reserve(n):
    while shutil.disk_usage(CACHE).free < n:
        print("low disk", flush=True)
        time.sleep(30)


def collect(parts):
    if "oi" in parts:
        data = []
        for i, d in enumerate(cal(MAIN, JAN), 1):
            reserve(1_300_000_000)
            for c in COINS:
                info = acquire("oi", c + "USDC", str(d))
                data.append(info)
            if i % 20 == 0 or i == 1:
                print("interest", i, d, len(data), flush=True)
        result = pd.DataFrame(data)
        assert len(result) == 606 * 2
        csv(result, SRC / "promo_oi.csv.gz")
    if "tape" in parts:
        files = pd.read_csv(SRC / "orb_sources.csv.gz")
        subset = files[files.kind.eq("aggTrades")]
        assert len(subset) == 48
        for r in subset.itertuples():
            reserve(2_000_000_000)
            start = time.monotonic()
            x = tape.get_month(r.symbol, date.fromisoformat(r.tag + "-01"), "monthly")
            [a] = x["raw"]
            assert a["sha256"] == r.sha256 and a["url"] == r.url
            print(
                "verified",
                r.symbol,
                r.tag,
                x["size"],
                round(time.monotonic() - start, 1),
                flush=True,
            )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("parts", choices=["oi", "tape"], nargs="+")
    collect(cli.parse_args().parts)
