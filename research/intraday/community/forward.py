"""One finite, public-only USD-M market-data observation. No authentication or orders."""

from __future__ import annotations

import argparse
import asyncio
import csv
from datetime import datetime, timezone
import gzip
import json
import os
from pathlib import Path
import shutil
import time
import urllib.request

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "cache" / "forward"
# Fixed ranks in the last day of the previous historical panel, 2026-11-30.
RANKS = {
    1: "BTC",
    2: "ETH",
    3: "ZEC",
    4: "SOL",
    6: "HYPE",
    9: "DOGE",
    12: "UNI",
    18: "WLD",
    24: "TAO",
    30: "LIT",
    36: "QNT",
}
SYMS = [x + "USDT" for x in RANKS.values()]
START = "2026-12-29T09:15:00+00:00"
END = "2026-12-29T21:00:00+00:00"
DEPTH = ("bid", "ask")
COLUMNS = dict(
    book=["recv", "E", "T", "s", "U", "u", "prev"]
    + [f"{side}{i}{f}" for side in DEPTH for i in range(1, 6) for f in ("p", "q")],
    bar=[
        "recv",
        "E",
        "s",
        "open_ms",
        "close_ms",
        "o",
        "h",
        "l",
        "c",
        "v",
        "q",
        "V",
        "Q",
        "n",
        "f",
        "L",
    ],
    trade=["recv", "E", "T", "s", "a", "p", "q", "nq", "m", "f", "l"],
    mark=["recv", "E", "s", "p", "i", "r", "next"],
    force=["recv", "E", "T", "s", "S", "q", "p", "ap", "z", "X"],
    sync=["sent", "recv", "server", "period_ms"],
    health=["time", "stream", "detail", "count", "connection"],
)
BASE = "https://fapi.binance.com/fapi/v1/"


def milliseconds(stamp):
    return int(datetime.fromisoformat(stamp).timestamp() * 1000)


def now():
    return time.time_ns() // 1_000_000


def unpack(d, recv):
    kind = d["e"]
    if kind == "depthUpdate":
        if len(d["a"]) != 5 or len(d["b"]) != 5:
            return None
        return "book", [recv, d["E"], d["T"], d["s"], d["U"], d["u"], d["pu"]] + [
            v for pair in d["b"] + d["a"] for v in pair[:2]
        ]
    if kind == "aggTrade":
        return "trade", [
            recv,
            d["E"],
            d["T"],
            d["s"],
            d["a"],
            d["p"],
            d["q"],
            d.get("nq", ""),
            int(d["m"]),
            d["f"],
            d["l"],
        ]
    if kind == "kline":
        k = d["k"]
        if not k["x"]:
            return None
        return "bar", [recv, d["E"], d["s"]] + [
            k[key]
            for key in ("t", "T", "o", "h", "l", "c", "v", "q", "V", "Q", "n", "f", "L")
        ]
    if kind == "markPriceUpdate":
        return "mark", [recv, d["E"], d["s"], d["p"], d["i"], d["r"], d["T"]]
    if kind == "forceOrder":
        o = d["o"]
        return "force", [
            recv,
            d["E"],
            o["T"],
            o["s"],
            o["S"],
            o["q"],
            o["p"],
            o["ap"],
            o["z"],
            o["X"],
        ]
    raise ValueError(f"unknown event {kind}")


class Files:
    def __init__(self, path):
        self.path = path
        self.writers = {}
        self.counts = {k: 0 for k in COLUMNS}

    def put(self, kind, row):
        slot = row[0] // 600000
        old = self.writers.get(kind)
        if old is None or old[0] != slot:
            if old:
                old[1].close()
            target = self.path / f"{kind}_{slot}.csv.gz"
            new = not target.exists()
            f = gzip.open(target, "at", compresslevel=2, encoding="utf-8", newline="")
            w = csv.writer(f, lineterminator="\n")
            if new:
                w.writerow(COLUMNS[kind])
            self.writers[kind] = (slot, f, w)
        self.writers[kind][2].writerow(row)
        self.counts[kind] += 1

    def health(self, stream, message, count=0, connection=0):
        self.put("health", [now(), stream, message, count, connection])

    def close(self):
        for _, f, _ in self.writers.values():
            f.close()


async def collect(store, group, route, channels, cutoff):
    import orjson
    import websockets

    url = "wss://fstream.binance.com/" + route + "/stream?streams=" + "/".join(channels)
    n = 0
    backoff = 1
    while now() < cutoff:
        n += 1
        count = 0
        try:
            async with websockets.connect(
                url,
                open_timeout=12,
                close_timeout=3,
                ping_interval=20,
                ping_timeout=20,
                max_queue=256,
            ) as ws:
                store.health(group, "connected", 0, n)
                while now() < cutoff:
                    raw = await asyncio.wait_for(ws.recv(decode=False), timeout=35)
                    received = now()
                    msg = orjson.loads(raw)
                    item = unpack(msg["data"], received)
                    if item and received < cutoff:
                        store.put(*item)
                    count += 1
                    if count > 80:
                        backoff = 1
        except (
            OSError,
            TimeoutError,
            websockets.exceptions.WebSocketException,
            KeyError,
            ValueError,
        ) as e:
            store.health(group, type(e).__name__ + " " + str(e)[:100], count, n)
            await asyncio.sleep(min(backoff, max(0, (cutoff - now()) / 1000)))
            backoff = min(90, backoff * 2)
            continue
        store.health(group, "done", count, n)


def clock():
    sent = now()
    t = time.monotonic_ns()
    with urllib.request.urlopen(BASE + "time", timeout=8) as r:
        data = r.read()
    received = now()
    return [
        sent,
        received,
        json.loads(data)["serverTime"],
        round((time.monotonic_ns() - t) / 1e6, 3),
    ]


async def heartbeat(store, end):
    k = 0
    while now() < end:
        if k % 4 == 0:
            try:
                store.put("sync", await asyncio.to_thread(clock))
            except Exception as e:
                store.health("clock", type(e).__name__)
        print(datetime.now(timezone.utc).isoformat(), store.counts, flush=True)
        for _, f, _ in store.writers.values():
            f.flush()
        if shutil.disk_usage(DATA).free < 850_000_000:
            raise RuntimeError("Reserve disk space")
        await asyncio.sleep(min(60, max(0, (end - now()) / 1000)))
        k += 1


async def measure():
    end = milliseconds(END) + 5000
    if now() >= end:
        raise SystemExit("The fixed observation period has ended")
    DATA.mkdir(parents=True, exist_ok=True)
    sub = DATA / str(now())
    sub.mkdir()
    store = Files(sub)
    lower = [s.lower() for s in SYMS]
    groups = [
        ("book", "public", [s + "@depth5@100ms" for s in lower]),
        ("trades", "market", [s + "@aggTrade" for s in lower]),
        (
            "events",
            "market",
            [
                s + suffix
                for s in lower
                for suffix in ("@kline_1m", "@markPrice@1s", "@forceOrder")
            ],
        ),
    ]
    print(os.getpid(), sub.name, START, END, flush=True)
    tasks = [asyncio.create_task(collect(store, *g, end)) for g in groups]
    try:
        await asyncio.gather(heartbeat(store, end), *tasks)
    finally:
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        store.close()
    print("complete", store.counts, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--collect", action="store_true", help="start the fixed, public observation"
    )
    if parser.parse_args().collect:
        asyncio.run(measure())
    else:
        print(START, END, RANKS)
