"""Independent public checks for settlement records and missing non-ASCII marks."""

from __future__ import annotations

import argparse
import json
import time
import urllib.parse
from collections import defaultdict
import pandas as pd

from archive import CACHE, SOURCE, keys
from external import raw, manifest

BASE = "https://fapi.binance.com/fapi/v1/"


def query(name, symbol, t0, t1, interval=""):
    params = dict(symbol=symbol, startTime=int(t0), endTime=int(t1) - 1, limit=1000)
    if interval:
        params["interval"] = interval
    return BASE + name + "?" + urllib.parse.urlencode(params)


def nonascii_sources():
    items = {(m, s) for m, s in keys("m1") if not s.isascii()}
    items.update(
        {
            (x.period, x.symbol)
            for x in pd.read_csv(SOURCE / "news_markets.csv").itertuples()
            if not x.symbol.isascii() and x.kind == "m1" and x.status == "ok"
        }
    )
    result = []
    for month, symbol in sorted(items):
        period = pd.Period(month, "M")
        for kind, name in [
            ("mark", "markPriceKlines"),
            ("premium", "premiumIndexKlines"),
        ]:
            rows = []
            for day in range(0, period.days_in_month, 3):
                left = (period.start_time + pd.Timedelta(days=day)).value // 10**6
                right = min(left + 259200000, (period + 1).start_time.value // 10**6)
                f = f"api/{kind}/{symbol}_{month}_{day:02d}.json"
                m = raw((f, query(name, symbol, left, right, "5m")))
                result.append(m)
                if m[2]:
                    data = json.loads((CACHE / f).read_bytes())
                    assert isinstance(data, list) and len(data) <= 864
                    assert all(left <= x[0] < right for x in data)
                    rows += data
            if rows:
                assert len(rows) == len(set(x[0] for x in rows))
                pd.DataFrame(rows).to_csv(
                    CACHE / f"api/{kind}/{symbol}_{month}.csv",
                    header=False,
                    index=False,
                )
            print(month, symbol, kind, len(rows), flush=True)
    manifest("supplement", result)


def funding_checks():
    by_pair = defaultdict(set)
    for m, s in keys("m1"):
        by_pair[s].add(pd.Period(m, "M"))
    for x in pd.read_csv(SOURCE / "news_markets.csv").itertuples():
        if x.kind == "fund" and x.status == "ok":
            by_pair[x.symbol].add(pd.Period(x.period, "M"))
    result = []
    for i, (s, months) in enumerate(sorted(by_pair.items())):
        groups = []
        for m in sorted(months):
            if not groups or groups[-1][1] + 2 < m:
                groups.append([m, m])
            else:
                groups[-1][1] = m
        for beg, end in groups:
            t = beg.start_time.value // 10**6
            stop = (end + 1).start_time.value // 10**6
            while t < stop:
                f = f"direct/{s}_{t}_{stop}.json"
                cache = (CACHE / f).exists()
                tick = time.monotonic()
                rec = raw((f, query("fundingRate", s, t, stop)))
                result.append(rec)
                if not cache:
                    time.sleep(max(0, 0.82 - (time.monotonic() - tick)))
                if not rec[2]:
                    break
                data = json.loads((CACHE / f).read_bytes())
                assert isinstance(data, list) and len(data) <= 1000
                assert all(
                    x["symbol"] == s and t <= x["fundingTime"] < stop for x in data
                )
                if len(data) < 1000:
                    break
                t = data[-1]["fundingTime"] + 1
        if not i % 20:
            print(i, len(by_pair), s, len(result), flush=True)
    manifest("direct", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("modes", nargs="+", choices=["extra", "direct"])
    for mode in p.parse_args().modes:
        if mode == "extra":
            nonascii_sources()
        if mode == "direct":
            funding_checks()
