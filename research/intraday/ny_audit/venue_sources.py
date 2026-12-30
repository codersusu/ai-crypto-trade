"""Public excerpts for the overlapping December 2026 cross-venue audit.

Fetch only exchange-provided market information. All parameters are public.
"""

import json
import time
from urllib.parse import urlencode
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from common import MAJORS, CACHE, SRC, csv, get, cache_bytes, ms, digest
from opportunities import calendar

DIR = CACHE / "venues"
OKX = "https://www.okx.com/api/v5/"
GATE = "https://api.gateio.ws/api/v4/futures/usdt/"
BG = "https://api.bitget.com/api/v2/mix/market/"
DAYS = calendar().query("weekday and date>='2026-12-01'").date.tolist()
FIRST = ms("2026-12-01")
LAST = ms("2026-12-29")


def retrieve(name, url, info, lag=0.16, headers=None):
    path = DIR / (name + ".json")
    if not path.exists():
        body = get(url, timeout=40, headers=headers)
        r = json.loads(body)
        if isinstance(r, dict) and str(r.get("code", "0")) not in ("0", "00000", "200"):
            raise ValueError((url, str(r)[:250]))
        cache_bytes(path, body)
        time.sleep(lag)
    data = json.loads(path.read_bytes())
    if isinstance(data, dict):
        data = data.get("data", data)
    info.append(
        dict(
            name=name,
            url=url,
            rows=len(data),
            headers=json.dumps(headers, sort_keys=True) if headers else "",
            sha256=digest(path),
            bytes=path.stat().st_size,
        )
    )
    return data


def api(venue, s):
    info = []
    name = f"{venue}_{s}_"
    metrics = []
    rates = []
    bars = []

    def pull(tag, url, query):
        return retrieve(name + tag, url + "?" + urlencode(query), info, 0.21)

    if venue == "okx":
        pair = s + "-USDT-SWAP"
        contract = pull(
            "contract", OKX + "public/instruments", dict(instType="SWAP", instId=pair)
        )[0]
        vals = pull(
            "rates", OKX + "public/funding-rate-history", dict(instId=pair, limit=100)
        )
        rates = [
            (int(z["fundingTime"]), float(z.get("realizedRate") or z["fundingRate"]))
            for z in vals
        ]
        for d in DAYS:
            begin = ms(d) + 13 * 3600000
            x = pull(
                "oi_" + d,
                OKX + "rubik/stat/contracts/open-interest-history",
                dict(
                    instId=pair,
                    period="5m",
                    begin=begin,
                    end=begin + 7 * 3600000,
                    limit=100,
                ),
            )
            metrics.extend((int(t), float(q), np.nan, np.nan, np.nan) for t, q, *_ in x)
    elif venue == "gate":
        pair = s + "_USDT"
        contract = retrieve(
            name + "contract_decimal",
            GATE + "contracts/" + pair,
            info,
            headers={"X-Gate-Size-Decimal": "1"},
        )
        vals = pull("rates", GATE + "funding_rate", dict(contract=pair, limit=150))
        rates = [(int(x["t"]) * 1000, float(x["r"])) for x in vals]
        for d in DAYS:
            end = ms(d) // 1000 + 20 * 3600
            x = pull(
                "oi_" + d,
                GATE + "contract_stats",
                dict(contract=pair, interval="5m", to=end, limit=100),
            )
            metrics.extend(
                (
                    int(v["time"]) * 1000,
                    float(v["open_interest"]),
                    float(v["mark_price"]),
                    float(v["long_taker_size"]),
                    float(v["short_taker_size"]),
                )
                for v in x
            )
        for i, a in enumerate(range(ms("2026-11-27") // 1000, LAST // 1000, 5 * 86400)):
            b = min(LAST // 1000, a + 5 * 86400)
            z = pull(
                "klines_" + str(i),
                GATE + "candlesticks",
                {"contract": pair, "interval": "5m", "from": a, "to": b - 1},
            )
            bars.extend(
                (
                    int(v["t"]) * 1000,
                    float(v["o"]),
                    float(v["h"]),
                    float(v["l"]),
                    float(v["c"]),
                    float(v["v"]) * float(contract["quanto_multiplier"]),
                    float(v["sum"]),
                )
                for v in z
            )
    else:
        pair = s + "USDT"
        q = dict(symbol=pair, productType="USDT-FUTURES")
        contract = pull("contract", BG + "contracts", q)[0]
        z = pull("rates", BG + "history-fund-rate", dict(**q, pageSize=100))
        rates = [(int(v["fundingTime"]), float(v["fundingRate"])) for v in z]
    for key, vals, cols in [
        ("rates", rates, "ms rate"),
        ("oi", metrics, "ms oi mark taker_buy taker_sell"),
        ("5m", bars, "ms o h l c v q"),
    ]:
        if not vals:
            continue
        x = pd.DataFrame(vals, columns=cols.split()).drop_duplicates().sort_values("ms")
        assert x.ms.is_unique
        x = x[(x.ms >= ms("2026-11-27")) & (x.ms < LAST)]
        print(name, key, len(x), x.ms.min(), x.ms.max(), flush=True)
        csv(x, name + key + ".csv.gz", SRC)
    (SRC / (name + "contract.json")).write_text(
        json.dumps(contract, sort_keys=True, indent=2) + "\n"
    )
    csv(info, name + "api.csv", SRC)


if __name__ == "__main__":
    with ThreadPoolExecutor(4) as th:
        tasks = [
            th.submit(api, k, s) for k in ("okx", "gate", "bitget") for s in MAJORS
        ]
        for f in tasks:
            f.result()
