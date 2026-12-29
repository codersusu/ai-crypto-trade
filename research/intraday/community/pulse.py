"""Simultaneous public market observation, no order or private endpoints."""

from __future__ import annotations

import argparse
import asyncio
from collections import Counter, deque
import csv
from decimal import Decimal
import gzip
import json
from pathlib import Path
import zlib
import websockets
from forward import milliseconds, now

START = milliseconds("2026-12-29T10:15:00+00:00")
END = milliseconds("2026-12-29T20:15:00+00:00")
BF = "wss://api-pub.bitfinex.com/ws/2"
BN = "wss://fstream.binance.com/public/stream?streams="
COINS = ("BTC", "ETH")
SYMS = [s + k for s in COINS for k in ("USDT", "USDC", "F0:USTF0")]
HERE = Path(__file__).parent / "cache" / "pulse"
FIELDS = ["sample", "s", "recv", "server", "lag"] + [
    f"{s}{i}{k}" for s in ("bid", "ask") for i in range(1, 6) for k in ("p", "q")
]


def short(a):
    s = str(a)
    if "e" not in s.lower():
        return s[:-2] if s.endswith(".0") else s
    if 0.000001 <= abs(a) < 1.0e21:
        return format(Decimal(s), "f")
    mantissa, exponent = s.lower().split("e")
    return mantissa + "e" + str(int(exponent))


class Depth:
    def __init__(self):
        self.bids = {}
        self.asks = {}

    def receive(self, data):
        if not data:
            return
        if isinstance(data[0], list):
            self.bids.clear()
            self.asks.clear()
            for item in data:
                self.receive(item)
            return
        price, count, amount = data[:3]
        levels = self.bids if amount > 0 else self.asks
        if count == 0:
            levels.pop(price, None)
        else:
            levels[price] = amount

    def latest(self, expected):
        bid = sorted(self.bids, reverse=True)[:25]
        ask = sorted(self.asks)[:25]
        seq = []
        for i in range(25):
            for levels, prices in ((self.bids, bid), (self.asks, ask)):
                if i < len(prices):
                    price = prices[i]
                    seq.extend([short(price), short(levels[price])])
        if zlib.crc32(":".join(seq).encode("ascii")) != expected % 2**32:
            raise ValueError("checksum")
        if len(bid) < 5 or len(ask) < 5 or not bid[0] < ask[0]:
            return None
        return [
            v
            for levels, prices in ((self.bids, bid), (self.asks, ask))
            for p in prices[:5]
            for v in (p, abs(levels[p]))
        ]


class Feed:
    def __init__(self, cut):
        self.until = cut
        self.books = {s: deque(maxlen=200) for s in SYMS}
        self.health = Counter()

    def commit(self, s, rx, ts, row):
        if row:
            self.health[s] += 1
            self.books[s].append((rx, ts, row))
        else:
            self.health["incomplete_" + s] += 1
            self.books[s].clear()

    async def bitfinex(self):
        async with websockets.connect(
            BF, open_timeout=12, close_timeout=2, max_queue=512
        ) as ws:
            await ws.send(json.dumps(dict(event="conf", flags=32768 + 65536 + 131072)))
            channels = {}
            seq = None
            while now() < self.until:
                raw = await asyncio.wait_for(ws.recv(), 25)
                seen = now()
                v = json.loads(raw)
                if isinstance(v, dict):
                    if v.get("event") == "conf" and v.get("status") == "OK":
                        for coin in COINS:
                            await ws.send(
                                json.dumps(
                                    dict(
                                        event="subscribe",
                                        channel="book",
                                        symbol=f"t{coin}F0:USTF0",
                                        prec="P0",
                                        freq="F0",
                                        len="25",
                                    )
                                )
                            )
                    elif v.get("event") == "subscribed":
                        channels[v["chanId"]] = (v["symbol"][1:], Depth())
                    elif v.get("event") == "error" or v.get("code") in (20051, 20060):
                        raise ValueError("service")
                    continue
                sym, book = channels[v[0]]
                idx, ts = v[-2:]
                if seq is not None and idx != seq + 1:
                    raise ValueError("sequence")
                seq = idx
                if v[1] == "hb":
                    continue
                if v[1] == "cs":
                    self.commit(sym, seen, ts, book.latest(v[2]))
                else:
                    book.receive(v[1])

    async def binance(self):
        url = BN + "/".join(
            s.lower() + "@depth5@100ms" for s in SYMS if s.endswith(("USDT", "USDC"))
        )
        async with websockets.connect(
            url, open_timeout=12, close_timeout=2, max_queue=512
        ) as ws:
            prev = {}
            while now() < self.until:
                raw = await asyncio.wait_for(ws.recv(), 25)
                stamp = now()
                v = json.loads(raw)["data"]
                s = v["s"]
                if s in prev and v["pu"] != prev[s]:
                    self.health["partial_link_" + s] += 1
                prev[s] = v["u"]
                sides = v["b"] + v["a"]
                row = (
                    [float(val) for item in sides for val in item]
                    if len(v["b"]) == len(v["a"]) == 5
                    else []
                )
                self.commit(s, stamp, v["E"], row)

    async def stream(self, provider):
        backoff = 2
        while now() < self.until:
            self.health["attempts_" + provider] += 1
            begin = now()
            try:
                await getattr(self, provider)()
            except Exception as e:
                for s in SYMS:
                    if s.endswith("USTF0") == (provider == "bitfinex"):
                        self.books[s].clear()
                reason = str(e) if isinstance(e, ValueError) else type(e).__name__
                if reason not in ("checksum", "sequence", "service"):
                    reason = type(e).__name__
                self.health[provider + "_" + reason] += 1
                print(now(), provider, reason, flush=True)
                if (now() - begin) > 90000:
                    backoff = 2
                await asyncio.sleep(min(max(0, (self.until - now()) / 1000), backoff))
                backoff = min(90, backoff * 2)

    async def sample(self, root, start):
        slot = None
        file = None
        try:
            t = max(start, (now() + 1999) // 2000 * 2000)
            while t < self.until:
                await asyncio.sleep(max(0, (t - now()) / 1000))
                lag = now() - t
                if file is None or t // 600000 != slot:
                    if file:
                        file.close()
                    slot = t // 600000
                    file = gzip.open(
                        root / f"{slot}.csv.gz", "wt", compresslevel=2, newline=""
                    )
                    w = csv.writer(file, lineterminator="\n")
                    w.writerow(FIELDS)
                for s in SYMS:
                    point = next(
                        (v for v in reversed(self.books[s]) if v[0] <= t), None
                    )
                    if point and lag <= 500:
                        rx, ts, values = point
                        w.writerow([t, s, rx, ts, lag, *values])
                        self.health[s + "_saved"] += 1
                if t % 300000 == 0:
                    print(t, dict(self.health), flush=True)
                    file.flush()
                t += 2000
        finally:
            if file:
                file.close()


async def capture(test=0):
    cut = now() + int(test) * 1000 if test else END
    if now() >= cut:
        raise ValueError("observation ended")
    folder = HERE / (("test_" if test else "") + str(now()))
    folder.mkdir(exist_ok=False, parents=True)
    s = Feed(cut)
    tasks = [asyncio.create_task(s.stream(name)) for name in ("binance", "bitfinex")]
    try:
        # Keep a rolling warm-up segment for validation while collecting.
        await s.sample(folder, now())
    finally:
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        (folder / "health.json").write_text(json.dumps(s.health, indent=2))
    print("done", dict(s.health), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--probe", type=int, choices=[15, 45])
    group.add_argument("--collect", action="store_true")
    asyncio.run(capture(p.parse_args().probe or 0))
