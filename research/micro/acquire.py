"""Optional data refresh via public USD-M trade, mark and aggregated-trade endpoints."""

from pathlib import Path
import datetime
import csv
import hashlib
import time
import json
import threading
import gzip
from urllib.request import urlopen
from urllib.parse import urlencode
from urllib.error import HTTPError
from concurrent.futures import ThreadPoolExecutor, as_completed
from decimal import Decimal

HERE = Path(__file__).resolve().parent
cache = HERE / "cache"
cache.mkdir(exist_ok=True)
lock = threading.Lock()
tick = [0.0]


def fetch(route, kwargs):
    url = "https://fapi.binance.com/fapi/v1/" + route + "?" + urlencode(kwargs)
    path = cache / (hashlib.sha256(url.encode()).hexdigest() + ".gz")
    if not path.exists():
        for i in range(4):
            with lock:
                start = max(tick[0], time.monotonic())
                tick[0] = start + 0.54
            time.sleep(max(0, start - time.monotonic()))
            try:
                with urlopen(url, timeout=24) as h:
                    b = h.read()
                result = json.loads(b)
                assert isinstance(result, list)
                break
            except HTTPError as e:
                if i == 3 or e.code in [400, 403, 404, 429, 418]:
                    raise
            except Exception:
                if i == 3:
                    raise
            time.sleep(2**i)
        with gzip.open(path, "wt") as f:
            json.dump(
                (
                    url,
                    hashlib.sha256(b).hexdigest(),
                    datetime.datetime.now(datetime.timezone.utc).isoformat(),
                    result,
                ),
                f,
            )
    return json.load(gzip.open(path))


def candles(item):
    d, s, kind = item
    start = int(
        datetime.datetime.fromisoformat(d).replace(tzinfo=datetime.timezone.utc).timestamp() * 1000
    )
    url, sha, dt, rec = fetch(
        kind,
        dict(
            symbol=s + "USDT",
            interval="1m",
            startTime=start,
            endTime=start + 86400000 - 1,
            limit=1500,
        ),
    )
    assert len(rec) == 1440 and all(r[0] == start + 60000 * i for i, r in enumerate(rec)), (
        d,
        s,
        kind,
        len(rec),
    )
    rows = []
    for i, r in enumerate(rec):
        row = [d, s, i] + [str(Decimal(x).normalize()) for x in r[1:5]]
        if kind == "klines":
            row += [r[5], r[7], r[8], r[9], r[10]]
        rows.append(row)
    return [url, sha, dt, len(rec)], rows


def main():
    x = list(csv.DictReader(open(HERE / "exposure.csv")))
    query = sorted({(r["date"], r["focus"], "klines") for r in x}) + sorted(
        {(r["date"], r["symbol"], "markPriceKlines") for r in x}
    )
    results = {}
    failed = []
    with ThreadPoolExecutor(5) as pool:
        jobs = {pool.submit(candles, k): k for k in query}
        for j in as_completed(jobs):
            k = jobs[j]
            try:
                results[k] = j.result()
            except Exception as e:
                failed.append([*k, str(e)])
                print("error", k, e, flush=True)
            if len(results) % 10 == 0:
                print(len(results), len(query), flush=True)
    with open(HERE / "sources.csv", "w") as fp:
        u = csv.writer(fp)
        u.writerow(["url", "sha256", "collected_utc", "rows"])
        for k in query:
            if k in results:
                u.writerow(results[k][0])
    with open(HERE / "failed.csv", "w") as fp:
        u = csv.writer(fp)
        u.writerow(["date", "symbol", "route", "exception"])
        u.writerows(failed)
    for route in ["klines", "markPriceKlines"]:
        with gzip.open(HERE / (route + ".csv.gz"), "wt") as h:
            w = csv.writer(h)
            w.writerow(
                ["date", "symbol", "minute", "o", "h", "l", "c"]
                + (
                    ["volume", "quote", "trades", "buy_vol", "buy_quote"]
                    if route == "klines"
                    else []
                )
            )
            for k in query:
                if k[2] == route and k in results:
                    w.writerows(results[k][1])
    if failed:
        raise RuntimeError("Incomplete days require investigation")


if __name__ == "__main__":
    main()
