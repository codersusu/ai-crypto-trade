"""Populate a separate Deribit public-options input snapshot. No trading APIs."""

import json, csv, gzip, hashlib, time, threading, datetime as dt, concurrent.futures as cf

MON = "JAN FEB MAR APR MAY JUN JUL AUG SEP OCT NOV DEC".split()
from pathlib import Path
from urllib.request import urlopen
from urllib.parse import urlencode
from urllib.error import HTTPError

ROOT = Path(__file__).resolve().parent
cache = ROOT / "raw"
UTC = dt.timezone.utc
live = "https://www.deribit.com/api/v2/public/"
hist = "https://history.deribit.com/api/v2/public/"
guard = threading.Lock()
tick = 0.0
assets = ["BTC", "ETH"]
days = [(dt.date(2025, 1, 3) + dt.timedelta(days=7 * k)) for k in range(103)]
assert days[-1].isoformat() == "2026-12-18"


def ts(day, h=0):
    return int(dt.datetime.combine(day, dt.time(h), UTC).timestamp() * 1000)


def name(asset, exp, k, side):
    return f"{asset}-{exp.day}{MON[exp.month - 1]}{exp.year % 100:02d}-{k}-{side}"


def fetch(job):
    global tick
    key, url = job
    file = cache / (key + ".json.gz")
    if file.exists():
        return key, json.load(gzip.open(file, "rt"))
    for i in range(6):
        with guard:
            now = time.monotonic()
            at = max(now, tick)
            tick = at + 0.19
        time.sleep(max(at - now, 0.0))
        try:
            with urlopen(url, timeout=22) as r:
                b = r.read()
            rec = json.loads(b)
            assert rec["testnet"] == False and "result" in rec
            break
        except HTTPError as e:
            b = e.read()
            rec = json.loads(b) if b.startswith(b"{") else {}
            if (
                e.code == 400
                and rec.get("error", {}).get("data", {}).get("param") == "instrument_name"
            ):
                print("unknown", key, str(rec)[:300], flush=True)
                break
            print("error", key, e.code, b[:240], flush=True)
            if i >= 5:
                raise
            time.sleep(2**i)
        except Exception as e:
            print(key, repr(e), flush=True)
            if i >= 5:
                raise
            time.sleep(2**i)
    data = {
        "url": url,
        "sha256": hashlib.sha256(b).hexdigest(),
        "captured": dt.datetime.now(UTC).isoformat(),
        "response": rec,
    }
    with gzip.open(file.with_suffix(".tmp"), "wt") as f:
        json.dump(data, f)
    file.with_suffix(".tmp").replace(file)
    return key, data


def batch(jobs):
    store = {}
    with cf.ThreadPoolExecutor(4) as w:
        futures = [w.submit(fetch, j) for j in jobs]
        for i, j in enumerate(cf.as_completed(futures)):
            k, a = j.result()
            store[k] = a
            if (i + 1) % 100 == 0:
                print(i + 1, len(jobs), flush=True)
    return store


def download():
    cache.mkdir(exist_ok=True)
    jobs = []
    for a in assets:
        pages = max(10, ((dt.datetime.now(UTC).date() - dt.date(2024, 8, 1)).days + 100) // 100)
        for i in range(pages):
            jobs.append(
                (
                    a + "_price" + str(i),
                    live
                    + "get_delivery_prices?"
                    + urlencode(dict(index_name=a.lower() + "_usd", offset=100 * i, count=100)),
                )
            )
        jobs.append(
            (
                a + "_dvol",
                live
                + "get_volatility_index_data?"
                + urlencode(
                    dict(
                        currency=a,
                        start_timestamp=ts(dt.date(2024, 8, 1)),
                        end_timestamp=ts(dt.date(2026, 12, 25)),
                        resolution="1D",
                    )
                ),
            )
        )
    files = batch(jobs)
    prices = {}
    dvol = {}
    for key, f in sorted(files.items()):
        cur = key[:3]
        for r in f["response"]["result"]["data"]:
            if key.endswith("dvol"):
                data = dt.datetime.fromtimestamp(r[0] / 1000, UTC)
                assert data.hour == 0
                dvol[cur, data.date()] = r[-1]
            else:
                date = dt.date.fromisoformat(r["date"])
                if dt.date(2024, 8, 1) <= date <= dt.date(2026, 12, 25):
                    assert (cur, date) not in prices
                    prices[cur, date] = r["delivery_price"]
    assert len(prices) == 1754 and all(k in dvol for k in prices), (
        "Historical delivery/DVOL archive incomplete"
    )
    print("delivery", len(prices), "dvol", len(dvol), flush=True)
    table(
        "indices",
        ["asset", "day", "delivery", "dvol_close"],
        [[a, d, v, dvol.get((a, d))] for (a, d), v in sorted(prices.items())],
    )
    trade = []
    info = []
    for a in assets:
        step = {"BTC": 1000, "ETH": 100}[a]
        for d in days:
            exp = d + dt.timedelta(days=7)
            k = round(prices[a, d] / step) * step
            for side in ["C", "P"]:
                sym = name(a, exp, k, side)
                params = dict(
                    instrument_name=sym,
                    start_timestamp=ts(d, 9),
                    end_timestamp=ts(d, 12) - 1,
                    count=1000,
                    sorting="asc",
                )
                trade.append(
                    (
                        sym + "_trades",
                        hist + "get_last_trades_by_instrument_and_time?" + urlencode(params),
                    )
                )
                info.append(
                    (sym + "_meta", live + "get_instrument?" + urlencode(dict(instrument_name=sym)))
                )
    files.update(batch(trade))
    files.update(batch(info))
    trades = []
    meta = []
    mf = "instrument_name creation_timestamp expiration_timestamp strike contract_size min_trade_amount maker_commission taker_commission tick_size settlement_currency".split()
    tf = "instrument_name timestamp trade_id direction amount price mark_price iv index_price combo_id block_trade_id".split()
    for key, f in sorted(files.items()):
        data = f["response"].get("result")
        if not data:
            continue
        if key.endswith("_trades"):
            assert not data["has_more"]
            for t in data["trades"]:
                assert key.split("_")[0] == t["instrument_name"]
                trades.append([t.get(i) for i in tf])
        if key.endswith("_meta"):
            assert key.split("_")[0] == data["instrument_name"]
            meta.append(
                [data[i] for i in mf] + [json.dumps(data["tick_size_steps"], sort_keys=True)]
            )
    assert len(meta) == 412 and all("result" in f["response"] for f in files.values()), (
        "Incomplete Deribit archive"
    )
    table("trades", tf, trades)
    table("metadata", mf + ["tick_steps"], meta)
    table(
        "sources",
        ["key", "url", "sha256", "captured", "server_us", "rows", "error"],
        [
            [
                key,
                f["url"],
                f["sha256"],
                f["captured"],
                f["response"].get("usIn"),
                count(f["response"]),
                str(f["response"].get("error", "")),
            ]
            for key, f in sorted(files.items())
        ],
    )
    print(len(files), len(trades), len(meta), flush=True)


def count(r):
    a = r.get("result", {})
    return len(a["trades"]) if "trades" in a else len(a["data"]) if "data" in a else int(bool(a))


def table(name, cols, records):
    with open(ROOT / (name + ".csv"), "w") as f:
        w = csv.writer(f)
        w.writerow(cols)
        w.writerows(records)


if __name__ == "__main__":
    download()
