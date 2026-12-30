"""Read-only Binance USD-M public REST data. No order or signed routes."""

from __future__ import annotations

import http.client
import json
import math
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from statistics import median

import requests

from foundation import (
    D,
    M,
    F,
    MAJORS,
    Invalid,
    encode,
    midnight,
    money,
    now,
    require,
    sha,
)


class PublicAuth(requests.auth.AuthBase):
    def __call__(self, r):
        for k in ("Authorization", "Cookie", "X-MBX-APIKEY"):
            r.headers.pop(k, None)
        return r


class Public:
    routes = {
        "time",
        "exchangeInfo",
        "klines",
        "fundingRate",
        "premiumIndex",
        "aggTrades",
        "markPriceKlines",
        "depth",
    }

    def __init__(self):
        self.local = threading.local()
        self.mutex = threading.Lock()
        self.next = 0
        self.slow_until = 0
        self.used = 0

    def get(self, method, *, timeout=12, tries=3, **params):
        require(method in self.routes, "non-public endpoint")
        if "symbol" in params:
            symbol = params["symbol"]
            require(symbol.isalnum() and symbol.endswith("USDT"), "non-USDT pair")
        if not hasattr(self.local, "session"):
            session = requests.Session()
            session.auth = PublicAuth()
            self.local.session = session
        session = self.local.session
        for i in range(tries):
            with self.mutex:
                ts = time.monotonic()
                start = max(self.next, ts, self.slow_until)
                self.next = start + 0.075
            if start > ts:
                time.sleep(start - ts)
            try:
                r = session.get(
                    "https://fapi.binance.com/fapi/v1/" + method,
                    params=params,
                    timeout=timeout,
                    allow_redirects=False,
                )
                received = now()
                weight = int(r.headers.get("X-MBX-USED-WEIGHT-1M", "0"))
                with self.mutex:
                    self.used = weight
                    if weight >= 1600 or r.status_code in (418, 429):
                        delay = max(
                            62 - received % 60000 / 1000,
                            int(r.headers.get("Retry-After", "1")),
                        )
                        self.slow_until = max(self.slow_until, time.monotonic() + delay)
                if r.status_code in (418, 429):
                    raise Invalid("rate limit " + str(r.status_code))
                if r.status_code == 200:
                    raw = r.content
                    return json.loads(raw), dict(
                        received=received,
                        ms=round(r.elapsed.total_seconds() * 1000),
                        url=r.url,
                        sha=sha(raw),
                        weight=weight,
                    )
                if r.status_code < 500:
                    raise Invalid(
                        "public route "
                        + method
                        + " HTTP "
                        + str(r.status_code)
                        + " "
                        + r.text[:90]
                    )
                err = "HTTP " + str(r.status_code)
            except (
                requests.RequestException,
                ValueError,
                http.client.HTTPException,
            ) as ex:
                err = type(ex).__name__
            if i + 1 < tries:
                time.sleep(0.35 * 2**i)
        raise Invalid(method + " " + err)

    def sync(self, count=4):
        rows = []
        for _ in range(count):
            start = now()
            raw, m = self.get("time", timeout=4, tries=1)
            end = m["received"]
            t = int(raw["serverTime"])
            rows.append(
                dict(
                    start=start,
                    end=end,
                    server=t,
                    rtt=end - start,
                    offset=t - (start + end) / 2,
                )
            )
        best = sorted(rows, key=lambda a: a["rtt"])[:3]
        offset = round(median([a["offset"] for a in best]))
        error = max(abs(a["offset"] - offset) + a["rtt"] / 2 for a in best)
        require(
            abs(offset) < F["max_clock_error_ms"] and error <= F["max_clock_error_ms"],
            "clock sync outside tolerance",
        )
        return dict(offset=offset, uncertainty=error, observations=rows)

    def info(self):
        v, m = self.get("exchangeInfo")
        pairs = {}
        for s in v["symbols"]:
            k = s["symbol"]
            if not (
                s["quoteAsset"] == "USDT"
                and s["marginAsset"] == "USDT"
                and s["contractType"] == "PERPETUAL"
                and s.get("underlyingType") == "COIN"
                and s["status"] == "TRADING"
                and k.endswith("USDT")
                and k.isalnum()
            ):
                continue
            require(k not in pairs and k == s["pair"], "duplicate or ambiguous name")
            fields = {v["filterType"]: v for v in s["filters"]}
            regular = fields["LOT_SIZE"]
            market = fields["MARKET_LOT_SIZE"]
            pct = fields["PERCENT_PRICE"]
            tick = fields["PRICE_FILTER"]
            # Use the stricter of market and limit size rules for both.
            step = max(money(regular["stepSize"]), money(market["stepSize"]))
            pairs[k] = dict(
                symbol=k,
                onboard=int(s["onboardDate"]),
                expiry=int(s["deliveryDate"]),
                step=step,
                tick=money(tick["tickSize"]),
                minimum=max(float(regular["minQty"]), float(market["minQty"]), step),
                maximum=min(money(regular["maxQty"]), money(market["maxQty"])),
                floor=money(fields["MIN_NOTIONAL"]["notional"]),
                up=money(pct["multiplierUp"]),
                down=money(pct["multiplierDown"]),
                min_price=float(tick["minPrice"]),
                max_price=money(tick["maxPrice"]),
                ioc=("IOC" in s["timeInForce"] and "LIMIT" in s["orderTypes"]),
            )
        require(
            set(MAJORS) <= set(pairs) and len(pairs) >= F["seats"],
            "incomplete contract directory",
        )
        return pairs, m

    def bars(self, symbol, start, end, period=M, marks=False, timeout=12, tries=3):
        require(
            (end - start) % period == 0
            and start % period == 0
            and end > start
            and end <= now(),
            "exclude incomplete bar",
        )
        size = (end - start) // period
        require(1 <= size <= 1500, "kline count")
        rows, meta = self.get(
            "markPriceKlines" if marks else "klines",
            symbol=symbol,
            interval={M: "1m", D: "1d"}[period],
            startTime=start,
            endTime=end - 1,
            limit=size,
            timeout=timeout,
            tries=tries,
        )
        last = start - period
        for a in rows:
            t = int(a[0])
            require(
                start <= t < end
                and t % period == 0
                and int(a[6]) == t + period - 1
                and t > last,
                "invalid kline time",
            )
            last = t
            o, h, low, c = map(money, a[1:5])
            require(low <= min(o, c) <= max(o, c) <= h, "invalid OHLC")
            if not marks:
                v, q, b, bq = map(float, (a[5], a[7], a[9], a[10]))
                require(
                    all(math.isfinite(u) for u in (q, v, b, bq))
                    and 0 <= b <= v + 1.0e-7
                    and 0 <= bq <= q + 0.0001
                    and (v > 0) == (q > 0)
                    and int(a[8]) >= 0,
                    "invalid turnover",
                )
        return rows, meta

    def funds(self, symbol, start, end):
        rows, meta = self.get(
            "fundingRate", symbol=symbol, startTime=start, endTime=end - 1, limit=1000
        )
        require(len(rows) < 1000, "truncated settlements")
        stamps = set()
        for a in rows:
            t = int(a["fundingTime"])
            require(
                a["symbol"] == symbol
                and t not in stamps
                and start <= t < end
                and math.isfinite(float(a["fundingRate"])),
                "invalid settlement",
            )
            stamps.add(t)
        return rows, meta

    def prints(self, symbol, start, end):
        # Used only for post-window verification and the FLOW comparator.
        require(start < end <= now() and end - start <= M, "closed print interval only")
        data = []
        evidence = []
        last = None
        for _ in range(120):
            args = dict(symbol=symbol, limit=1000)
            if last is None:
                args.update(startTime=start, endTime=end - 1)
            else:
                args.update(fromId=last + 1)
            rows, m = self.get("aggTrades", **args)
            evidence.append(m)
            for x in rows:
                t = int(x["T"])
                num = int(x["a"])
                if t >= end:
                    return data, evidence
                require(
                    start <= t and (last is None or num == last + 1),
                    "print time or sequence gap",
                )
                require(not data or t >= data[-1][0], "out-of-order trade")
                data.append([t, num, money(x["p"]), money(x["q"]), -1 if x["m"] else 1])
                last = num
            if len(rows) < 1000:
                return data, evidence
        raise Invalid("too many trade pages")


def parallel(items, call, workers=4):
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(call, items))


def eligible(bars, onboard, asof):
    end = midnight(asof) + D
    origin = end - F["listed_days"] * D
    if onboard >= origin + D:
        return None
    h = [q for q in bars if origin <= q[0] < end and q[0] >= onboard // D * D]
    if len(h) != F["listed_days"] or any(
        a[0] != origin + j * D for j, a in enumerate(h)
    ):
        return None
    if not all(
        q[1] > 0 and 0 <= q[3] <= q[2] and q[2] > 0 for q in h[-F["valid_days"] :]
    ):
        return None
    amount = median(q[2] for q in h[-F["median_days"] :])
    return (
        amount
        if amount >= F["median_floor"] and h[-1][2] >= F["turnover_floor"]
        else None
    )


def prepare(api, store, days):
    """Request daily lines once per rolling cohort. Never use D-1 or current turnover."""
    require(bool(days) and sorted(days) == days, "rank dates")
    start = midnight(days[0]) - (F["lag_days"] + F["listed_days"] - 1) * D
    end = midnight(days[-1]) - (F["lag_days"] - 1) * D
    require(end <= now() and (end - start) // D <= 145, "invalid rank period")
    name = f"universe/{days[-1]}"
    if record := store.get(name):
        return persist_ranks(store, days, record, resolve_ranks(days, record))
    pairs, m = api.info()
    catalog = store.get("bootstrap/catalog")
    if catalog:
        recent = {k for k, v in catalog.items() if v["onboard"] < end}
        require(
            len(recent & set(pairs)) >= len(recent) * 0.97,
            "directory overlap below 97 percent",
        )
    else:
        store.put("bootstrap/catalog", pairs)
    symbols = sorted(
        k for k, s in pairs.items() if s["onboard"] < end - (F["listed_days"] - 1) * D
    )
    require(len(symbols) >= F["seats"], "too few seasoned contracts")
    store.status(
        "daily_market",
        origin=str(days[0]),
        end=str(days[-1]),
        contracts=len(symbols),
        listed=len(pairs),
    )

    def daydata(k):
        a, b = api.bars(k, start, end, period=D)
        return k, dict(
            values=[[int(q[0]), float(q[4]), float(q[7]), float(q[10])] for q in a],
            source=b,
        )

    products = {}
    for i in range(0, len(symbols), 60):
        products.update(parallel(symbols[i : i + 60], daydata))
        print("daily markets", len(products), "weight", api.used, flush=True)
    evidence = {"catalog": pairs, "source": m, "markets": products, "funds": {}}
    chosen = resolve_ranks(days, evidence, api)
    return persist_ranks(store, days, evidence, chosen)


def resolve_ranks(days, evidence, api=None):
    """Pure replay if an immutable market snapshot is already present."""
    pairs = evidence["catalog"]
    products = evidence["markets"]
    symbols = sorted(products)
    end = midnight(days[-1]) - (F["lag_days"] - 1) * D
    # Only the highest ranked candidates can enter the selected 36.
    raw = {}
    for day in days:
        asof = day - timedelta(days=F["lag_days"])
        valid = {
            k: eligible(p["values"], pairs[k]["onboard"], asof)
            for k, p in products.items()
        }
        raw[day] = sorted(
            ((k, v) for k, v in valid.items() if v is not None),
            key=lambda p: (-p[1], p[0]),
        )

    def settlements(k):
        require(api is not None, "missing settlement evidence")
        a, b = api.funds(
            k, midnight(days[0]) - (F["lag_days"] + F["funding_days"] - 1) * D, end
        )
        return k, dict(values=a, source=b)

    chosen = {}
    for n in range(40, len(symbols) + 40, 20):
        need = {k for group in raw.values() for k, _ in group[:n]} | set(MAJORS)
        evidence["funds"].update(
            parallel(sorted(need - evidence["funds"].keys()), settlements, 3)
        )
        for day in days:
            asof = day - timedelta(days=F["lag_days"])
            last = midnight(asof)
            dates = {last - i * D for i in range(F["funding_days"])}
            good = []
            for k, amount in raw[day][:n]:
                rows = evidence["funds"][k]["values"]
                if dates <= {int(t["fundingTime"]) // D * D for t in rows}:
                    good.append(
                        dict(symbol=k, rank=len(good) + 1, median=amount, info=pairs[k])
                    )
            a = {q["symbol"]: q for q in good}
            require(set(MAJORS) <= set(a), "major missing from eligible set")
            top = [a[k] for k in MAJORS] + [
                v for v in good if v["symbol"] not in MAJORS
            ][: F["seats"] - 2]
            if len(top) == F["seats"]:
                chosen[day] = dict(day=str(day), cutoff=str(asof), rows=top)
        if len(chosen) == len(days):
            break
    require(len(chosen) == len(days), "incomplete funding admission")
    return chosen


def persist_ranks(store, days, evidence, chosen):
    name = f"universe/{days[-1]}"
    # Keep one immutable recording of inputs to these ranks.
    if store.get(name) is None:
        store.put(name, evidence)
    else:
        require(
            sha(encode(store.get(name))) == sha(encode(evidence)),
            "rank source collision",
        )
    for day, ranking in chosen.items():
        key = f"rank/{day}"
        if store.get(key) is None:
            store.put(key, dict(**ranking, evidence=name, received=now()))
        print(day, [(q["symbol"], q["rank"]) for q in ranking["rows"]], flush=True)
    return chosen
