"""Only unauthenticated GETs on a fixed list of Binance USD-M public data paths."""

import asyncio
import gzip
import hashlib
import json
import time
from math import isfinite
from pathlib import Path

import httpx

from . import DAY, HOUR, VERSION
from .ledger import Incomplete
from .strategy import advance

REST = "https://fapi.binance.com"
PATHS = frozenset(
    {
        "time",
        "exchangeInfo",
        "premiumIndex",
        "fundingRate",
        "klines",
        "markPriceKlines",
        "depth",
        "fundingInfo",
    }
)
PLAN = "0de8123e85f55c27bb949df7db6b7ef90b16712639ae5e89567fd744ad720d1b"


def seed():
    raw = Path(__file__).with_name("seed.json.gz").read_bytes()
    if hashlib.sha256(raw).hexdigest() != PLAN:
        raise Incomplete("Frozen seed checksum mismatch")
    z = json.loads(gzip.decompress(raw))
    if z["version"] != VERSION:
        raise Incomplete("Different strategy version")
    return z


def daily(ts):
    return int(ts // DAY) * DAY


def hourly(ts):
    return int(ts // HOUR) * HOUR


def positive(x):
    p = float(x)
    if not isfinite(p) or p <= 0:
        raise Incomplete("Invalid market price or size")
    return p


def contracts(payload):
    rules = {}
    for c in payload["symbols"]:
        if not (
            c["quoteAsset"] == c["marginAsset"] == "USDT"
            and c["contractType"] == "PERPETUAL"
            and c["underlyingType"] == "COIN"
        ):
            continue
        f = {x["filterType"]: x for x in c["filters"]}
        if c["status"] != "TRADING" and "MARKET_LOT_SIZE" not in f:
            continue
        lot, market = f["LOT_SIZE"], f["MARKET_LOT_SIZE"]
        k = c["symbol"]
        rules[k] = dict(
            id=int(c["onboardDate"]),
            end=int(c["deliveryDate"]) // 1000,
            status=c["status"],
            step=max(positive(lot["stepSize"]), float(market["stepSize"])),
            min_qty=max(positive(lot["minQty"]), float(market["minQty"])),
            max=min(positive(lot["maxQty"]), positive(market["maxQty"])),
            min=positive(f["MIN_NOTIONAL"]["notional"]),
        )
    if rules.get("BTCUSDT", {}).get("status") != "TRADING":
        raise Incomplete("Incomplete contract catalog")
    return rules


def active(rules, at):
    return {
        k: r
        for k, r in rules.items()
        if r["status"] == "TRADING" and r["id"] <= at * 1000 < r["end"] * 1000
    }


def bar(raw, ts, width, now, closed=True):
    if (
        int(raw[0]) != ts * 1000
        or int(raw[6]) != (ts + width) * 1000 - 1
        or (closed and now < ts + width)
    ):
        raise Incomplete("Bar not closed or off UTC grid")
    if not closed:
        return positive(raw[1])
    o, hi, lo, c = map(positive, raw[1:5])
    if not lo <= min(o, c) <= max(o, c) <= hi:
        raise Incomplete("Invalid OHLC")
    vol, quote, buy = map(float, [raw[5], raw[7], raw[10]])
    if not (0 <= buy <= quote and vol >= 0 and isfinite(vol + quote)):
        raise Incomplete("Invalid volume")
    return dict(
        open=o,
        high=hi,
        low=lo,
        close=c,
        volume=vol,
        quote=quote,
        buy=buy,
        vwap=quote / vol if vol else 0.0,
    )


def payment(raw):
    ms = int(raw["fundingTime"])
    t = round(ms / (HOUR * 1000)) * HOUR
    if abs(ms - t * 1000) > 60_000:
        raise Incomplete("Settlement not on hourly grid")
    rate = float(raw["fundingRate"])
    if not isfinite(rate):
        raise Incomplete("Invalid funding rate")
    return dict(symbol=raw["symbol"], t=t, ms=ms, rate=rate, price=positive(raw["markPrice"]))


def funding_flag(records, last):
    flag = 0
    for p in records:
        if last is not None and p["t"] <= last:
            raise Incomplete("Nonmonotonic funding")
        elapsed = min(8, max(1, (p["t"] - last) // HOUR)) if last is not None else 1
        flag = max(flag, 2 if abs(p["rate"]) >= 0.001 * elapsed / 8 else 1)
        last = p["t"]
    return flag, last


def marks(payload, allowed, now):
    result = {}
    for r in payload:
        k = r["symbol"]
        ts = r["time"] / 1000
        if k not in allowed or not -5 <= now - ts <= 30:
            continue
        result[k] = dict(price=positive(r["markPrice"]), ts=ts, next=int(r["nextFundingTime"]) // 1000)
    if "BTCUSDT" not in result:
        raise Incomplete("Stale public marks")
    return result


class Public:
    def __init__(self):
        # No default exchange keys, no redirects and no private POST method.
        self.client = httpx.AsyncClient(
            base_url=REST, timeout=12, follow_redirects=False, limits=httpx.Limits(max_connections=12)
        )
        self.pool = asyncio.Semaphore(10)
        self.priority = asyncio.Semaphore(2)
        self.lock = asyncio.Lock()
        self.after = 0.0
        self.blocked = 0.0
        self.offset = 0.0
        self.last_sync = 0.0
        self.rtt = 0.0

    def now(self):
        return time.time() + self.offset

    async def close(self):
        await self.client.aclose()

    async def get(self, name, **params):
        if name not in PATHS:
            raise ValueError("Non-public endpoint")
        weight = {
            "premiumIndex": 10,
            "depth": 5 if params.get("limit", 10) > 50 else 2,
            "fundingRate": 8,
        }.get(name, 1)
        status = "timeout"
        for attempt in range(3):
            # Preserve live mark/clock checks during hundreds of daily bar requests.
            pool = self.priority if name in ("time", "exchangeInfo", "premiumIndex") else self.pool
            async with pool:
                async with self.lock:
                    if self.blocked > time.monotonic():
                        raise Incomplete("Upstream cooldown")
                    await asyncio.sleep(max(0.0, self.after - time.monotonic()))
                    self.after = time.monotonic() + 0.064 * weight
                try:
                    r = await self.client.get("/fapi/v1/" + name, params=params)
                    status = r.status_code
                    if status in (418, 429):
                        delay = r.headers.get("retry-after", "120")
                        self.blocked = time.monotonic() + (
                            max(65, int(delay)) if delay.isdigit() else 120
                        )
                        raise Incomplete(f"Binance HTTP {status} cooldown")
                    if status == 200:
                        return r.json()
                    if status < 500:
                        break
                except (httpx.HTTPError, ValueError):
                    pass
            await asyncio.sleep(2**attempt)
        raise Incomplete(f"Binance {name} unavailable ({status})")

    async def sync(self):
        t = time.time()
        server = (await self.get("time"))["serverTime"] / 1000
        t1 = time.time()
        self.rtt = t1 - t
        self.offset = server - (t + t1) / 2
        if abs(self.offset) > 5 or self.rtt > 5:
            raise Incomplete("Clock offset or RTT over 5s")
        self.last_sync = t1

    async def catalog(self):
        return contracts(await self.get("exchangeInfo"))

    async def prices(self, rules):
        data = await self.get("premiumIndex")
        return marks(data, rules, self.now())

    async def many(self, keys, fn):
        tasks = [asyncio.create_task(fn(k)) for k in sorted(keys)]
        try:
            values = await asyncio.gather(*tasks)
        except BaseException:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            raise
        return dict(zip(sorted(keys), values, strict=True))

    async def bars(self, k, start, count, width=HOUR, mark=False, opening=False):
        if not (1 <= count <= 99 and width in (DAY, HOUR)):
            raise ValueError("Unsupported bar range")
        response = await self.get(
            "markPriceKlines" if mark else "klines",
            symbol=k,
            interval="1d" if width == DAY else "1h",
            startTime=start * 1000,
            endTime=(start + count * width) * 1000 - 1,
            limit=count,
        )
        if len(response) != count:
            raise Incomplete(f"Missing bars {k}")
        return [
            bar(r, start + i * width, width, self.now(), not opening) for i, r in enumerate(response)
        ]

    async def rates(self, start, end, allowed):
        """One hour per page. Never drop symbols sharing a funding timestamp."""
        result = {}
        for ts in range(start, end, HOUR):
            data = await self.get(
                "fundingRate", startTime=ts * 1000, endTime=(ts + HOUR) * 1000 - 1, limit=1000
            )
            if len(data) >= 1000:
                raise Incomplete("Ambiguous funding page (1000)")
            for raw in data:
                if raw["symbol"] not in allowed:
                    continue
                pay = payment(raw)
                key = pay["symbol"], pay["t"]
                if pay["t"] != ts or pay["ms"] > self.now() * 1000 or key in result:
                    raise Incomplete("Duplicate or misaligned settlement")
                result[key] = pay
        return result

    async def verify_reschedule(self, symbol, ts, listing):
        """Prove that a forecast was superseded, never infer a zero payment.

        Require a published schedule change within this actual funding period,
        plus independent per-symbol history. The current schedule alone cannot
        excuse a missing historical payment. Fail closed on ambiguous evidence.
        """
        if symbol == "BTCUSDT" or ts % HOUR or self.now() < ts:
            return None
        info = await self.get("fundingInfo")
        matches = [r for r in info if r["symbol"] == symbol]
        if len(matches) != 1:
            return None
        row = matches[0]
        interval = row.get("fundingIntervalHours")
        updated = row.get("updateTime")
        if interval not in (2, 4, 8) or not isinstance(updated, int):
            return None
        width = int(interval) * HOUR
        previous = ts - ts % width
        following = previous + width
        if not (listing <= previous * 1000 <= updated < ts * 1000 and previous < ts < following):
            return None
        # A fresh per-symbol history must contain exactly the expected anchor(s).
        # Only record timestamps here. The ordinary settlement loop reads the
        # price/amount for the later payment at its own hour.
        checked = int(self.now() * 1000)
        data = await self.get(
            "fundingRate",
            symbol=symbol,
            startTime=previous * 1000,
            endTime=min(checked, (following + 60) * 1000),
            limit=32,
        )
        if not data or len(data) > 2 or any(x["symbol"] != symbol for x in data):
            return None
        history = [payment(x) for x in data]
        if any(x["ms"] > checked for x in history):
            return None
        observed = [x["t"] for x in history]
        if checked >= following * 1000:
            if observed != [previous, following]:
                return None
            source = "settled"
        else:
            if observed != [previous]:
                return None
            mark = await self.get("premiumIndex", symbol=symbol)
            if (
                mark.get("symbol") != symbol
                or mark.get("nextFundingTime") != following * 1000
                or not -5 <= self.now() - mark["time"] / 1000 <= 30
                or mark["time"] < ts * 1000
                or self.now() >= following
            ):
                return None
            source = "announced"
        return dict(
            symbol=symbol,
            listing=listing,
            expected=ts,
            previous=previous,
            next=following,
            interval_hours=interval,
            updated_ms=updated,
            source=source,
            checked_ms=checked,
        )

    async def candles(self, symbols, start):
        async def fetch(k):
            a, b = await self.bars(k, start - HOUR, 2)
            return dict(
                price=b["vwap"],
                size=min(a["volume"], b["volume"]),
                quote=b["quote"],
                start=start,
                prior_size=a["volume"],
                current_size=b["volume"],
            )

        return await self.many(symbols, fetch)

    async def ranges(self, symbols, start):
        async def fetch(k):
            return (await self.bars(k, start, 1, mark=True))[0]

        return await self.many(symbols, fetch)

    async def opens(self, symbols, start):
        async def fetch(k):
            return (await self.bars(k, start, 1, opening=True))[0]

        return await self.many(symbols, fetch)

    async def depth(self, k, levels=10):
        if levels not in (10, 100):
            raise ValueError("Unsupported depth")
        a = await self.get("depth", symbol=k, limit=levels)
        now = self.now()
        if not -2 <= now - a["T"] / 1000 <= 8:
            raise Incomplete("Stale depth")
        sides = {s: [[positive(p), positive(q)] for p, q in a[s]] for s in ("bids", "asks")}
        if not all(sides.values()) or sides["bids"][0][0] >= sides["asks"][0][0]:
            raise Incomplete("Empty or crossed book")
        return dict(**sides, exchange=a["T"], received=int(now * 1000), seq=a["lastUpdateId"])


def bind_listings(st, rules):
    """Pin the R12 listing identities to the exchange onboard millisecond IDs once."""
    if st.get("bound"):
        return
    for k, a in st["market"].items():
        r = rules.get(k)
        if not r or r["id"] // 1000 >= a["id"] + DAY:
            continue  # possible relisting: next data starts from zero
        a["id"] = r["id"]
        for sig in st["recent"]:
            if k in sig["listings"]:
                sig["listings"][k] = r["id"]
    st["bound"] = True


async def refresh(api, st, rules, end):
    """Append completed daily bars only, in small ordered chunks, through end inclusive."""
    bind_listings(st, rules)
    start = st["asof"] + DAY
    if end >= daily(api.now()) or end % DAY or end - start > 6 * DAY:
        raise Incomplete("Invalid daily backfill range")
    if end < start:
        return []
    archive = []
    universe = {
        k: r
        for k, r in rules.items()
        if r["status"] in ("TRADING", "SETTLING", "DELIVERED", "CLOSE", "CLOSED")
        and r["id"] // 1000 < end + DAY
        and daily(r["end"]) > start
    }

    # A truncated exchange catalog must not silently erase the screening history.
    prior_symbols = set(st["market"])
    if prior_symbols and len(prior_symbols & universe.keys()) < 0.97 * len(prior_symbols):
        raise Incomplete("Contract catalog coverage below threshold")

    async def daily_rows(k):
        a = max(start, daily(universe[k]["id"] // 1000))
        # A delisting after the cutoff cannot remove a fully observed earlier day.
        stop = min(end + DAY, daily(universe[k]["end"]))
        if stop <= a:
            return {}
        data = await api.bars(k, a, (stop - a) // DAY, DAY)
        return {a + j * DAY: row for j, row in enumerate(data)}

    bars = await api.many(universe, daily_rows)
    rates = await api.rates(start, end + DAY, universe)
    for t in range(start, end + DAY, DAY):
        rows = {}
        paid = 0
        for k, r in universe.items():
            if t not in bars[k]:
                continue
            d = bars[k][t]
            prior = st["market"].get(k, {})
            last = prior.get("last") if prior.get("id") == r["id"] else None
            records = [rates[k, h] for h in range(t, t + DAY, HOUR) if (k, h) in rates]
            flag, last = funding_flag(records, last)
            paid += int(flag > 0)
            rows[k] = (d["close"], d["quote"], d["buy"], flag, r["id"], last)
        if not rows or "BTCUSDT" not in rows or paid < 0.97 * len(rows):
            raise Incomplete("Daily funding coverage below threshold")
        advance(st, t, rows)
        archive.append((t, rows))
    return archive


class MarkStream:
    """One-second position marks for monitoring and F child risk checks, with REST backup."""

    def __init__(self):
        self.values = {}
        self.connects = 0

    @staticmethod
    def path(keys):
        from urllib.parse import quote

        streams = "/".join(quote(k.lower(), safe="") + "@markPrice@1s" for k in sorted(keys))
        return "wss://fstream.binance.com/market/stream?streams=" + streams

    def ingest(self, message, keys, now):
        data = message["data"]
        symbol = data["s"]
        ts = data["E"] / 1000
        if data.get("e") != "markPriceUpdate" or symbol not in keys or not -3 <= now - ts <= 5:
            return False
        if self.values.get(symbol, {}).get("ts", 0) >= ts:
            return False
        self.values[symbol] = dict(ts=ts, price=positive(data["p"]), next=int(data["T"]) // 1000)
        return True

    def merge(self, rest, keys, now):
        observed = {k: v for k, v in self.values.items() if k in keys and -3 <= now - v["ts"] <= 5}
        prices = dict(rest)
        for k, r in observed.items():
            if r["ts"] > rest.get(k, {}).get("ts", 0):
                prices[k] = r
        return prices, {"expected": len(keys), "recent": len(observed), "connections": self.connects}

    async def watch(self, wanted, clock):
        from websockets.asyncio.client import connect as socket
        from websockets.exceptions import WebSocketException

        backoff = 2.0
        while True:
            keys = wanted()
            try:
                async with socket(
                    self.path(keys),
                    open_timeout=9,
                    close_timeout=2,
                    max_size=262144,
                    ping_interval=20,
                    ping_timeout=15,
                ) as ws:
                    self.connects += 1
                    self.values = {}
                    last = clock()
                    while keys == wanted():
                        raw = await asyncio.wait_for(ws.recv(), timeout=9)
                        if self.ingest(json.loads(raw), keys, clock()):
                            last = clock()
                            backoff = 2.0
                        if clock() - last > 12:
                            raise Incomplete("Stale public stream")
            except (
                WebSocketException,
                OSError,
                TimeoutError,
                Incomplete,
                KeyError,
                ValueError,
                TypeError,
            ):
                # Degraded mode is exposed by the UI and independently polled REST takes over.
                await asyncio.sleep(backoff)
                backoff = min(120.0, 2 * backoff)
