"""Timestamp audit and independent, non-tradable listing-event diagnostics."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
import json
import re
import pandas as pd

from archive import CACHE, SOURCE, retrieve
from external import raw, manifest

DETAIL = "https://www.binance.com/bapi/composite/v1/public/cms/article/detail/query?articleCode="
SYMBOL = r"[A-Z0-9\u4e00-\u9fff]{1,24}"


def matches(title):
    if title.startswith("Binance Will List "):
        return "list", re.findall(r"\((" + SYMBOL + r")\)", title)
    m = re.fullmatch(r"Binance Will Delist (.+) on \d{4}-\d\d-\d\d", title.strip())
    if not m:
        return "", []
    xs = re.split(r",\s*|\s+and\s+", m[1].replace(", and ", ", "))
    if all(re.fullmatch(SYMBOL, s) for s in xs):
        return "delist", xs
    return "", []


def enrich(rec):
    typ, syms = matches(rec.title)
    if not syms:
        return None
    f = f"articles/{rec.code}.json"
    m = raw((f, DETAIL + rec.code))
    b = (CACHE / f).read_bytes() if m[2] else b"{}"
    if b[:2] == b"\x1f\x8b":
        b = gzip.decompress(b)
    x = json.loads(b).get("data") or {}
    pub = pd.to_datetime(x.get("publishDate") or None, unit="ms")
    t = max(rec.time, pub) if pub else rec.time
    edit = x.get("lastUpdateTime") or 0
    confirmed = bool(
        x.get("title") == rec.title
        and pub
        and abs((pub - rec.time).total_seconds()) <= 60
    )
    original = confirmed and str(x.get("version")) == "1" and edit <= t.value // 10**6
    fields = dict(
        code=rec.code,
        kind=typ,
        release=rec.time,
        publish=pub,
        observed=t,
        verified_time=confirmed,
        version=x.get("version"),
        last_update_ms=edit,
        unchanged_proxy=original,
    )
    return m, [dict(**fields, symbol=s + "USDT") for s in syms]


def select():
    x = pd.read_csv(CACHE / "news.csv", parse_dates=["time"])
    rows = []
    info = []
    with ThreadPoolExecutor(3) as pool:
        for i in pool.map(enrich, x.itertuples(index=False)):
            if i:
                m, j = i
                info.append(m)
                rows.extend(j)
    manifest("details", info)
    d = pd.DataFrame(rows).drop_duplicates(["code", "symbol"])
    d.to_csv(
        SOURCE / "announcements.csv", index=False, date_format="%Y-%m-%d %H:%M:%S.%f"
    )
    print(
        d.groupby("kind").agg(
            {
                "code": "nunique",
                "symbol": "size",
                "verified_time": "sum",
                "unchanged_proxy": "sum",
            }
        ),
        flush=True,
    )


def downloads():
    a = pd.read_csv(SOURCE / "announcements.csv", parse_dates=["observed"])
    keys = set()
    for x in a.itertuples():
        t = x.observed.ceil("min")
        for dt in [t - pd.Timedelta(hours=2), t, t + pd.Timedelta(hours=6)]:
            for s in [x.symbol, "BTCUSDT"]:
                for k in ["m1", "fund", "mark"]:
                    keys.add((k, (dt.strftime("%Y-%m"), s), True))
    with ThreadPoolExecutor(4) as pool:
        z = pd.DataFrame(
            pool.map(retrieve, sorted(keys)),
            columns=[
                "kind",
                "period",
                "symbol",
                "status",
                "bytes",
                "sha256",
                "verified",
            ],
        )
    z.to_csv(SOURCE / "news_markets.csv", index=False)
    print(z.groupby(["kind", "status"]).size())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--select", action="store_true", help="update release records from CMS snapshot"
    )
    p.add_argument(
        "--data",
        action="store_true",
        help="fetch market inputs for the selected releases",
    )
    args = p.parse_args()
    if args.select:
        select()
    if args.data:
        downloads()
