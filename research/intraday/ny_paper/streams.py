"""Short-lived public streams for IOC evidence and a separate mark-only monitor."""

from __future__ import annotations

import json
import threading
import time
from collections import deque
from urllib.parse import quote

from websockets.sync.client import connect

from foundation import F, M, money, now, require


def wait_at(t, offset=0):
    """Absolute UTC ms. Never trigger early on a spurious wake-up."""
    while (left := t - offset - now()) > 0:
        time.sleep(min(left / 1000, 5))
    return now() + offset


class Feed:
    """One reader per public endpoint, no subscription to an account stream."""

    def __init__(self, symbol, minute, clock, monitor=False):
        require(symbol.isalnum() and symbol.endswith("USDT"), "symbol")
        self.symbol = symbol
        self.t = minute
        self.clock = clock
        self.offset = clock["offset"]
        self.monitor = monitor
        self.lock = threading.Lock()
        self.stopping = threading.Event()
        self.depth = deque(maxlen=150)
        self.marks = deque(maxlen=240)
        self.errors = deque(maxlen=80)
        self.events = {}
        self.trades = []
        self.closed = {}
        self.threads = []

    def __enter__(self):
        name = quote(self.symbol.lower(), safe="")
        paths = {"market": name + "@markPrice@1s"}
        if not self.monitor:
            paths["public"] = name + "@depth20@100ms"
            paths["market"] += "/" + name + "@aggTrade/" + name + "@kline_1m"
        for stream, subs in paths.items():
            url = "wss://fstream.binance.com/" + stream + "/stream?streams=" + subs
            th = threading.Thread(target=self._read, args=(url, stream), daemon=True)
            self.threads.append(th)
            th.start()
        return self

    def stop(self):
        self.stopping.set()

    def __exit__(self, *exc):
        self.stop()
        for th in self.threads:
            th.join(timeout=1.5)

    def _read(self, url, stream):
        conn = 0
        delay = 0.35
        while not self.stopping.is_set():
            conn += 1
            try:
                with connect(
                    url,
                    open_timeout=6,
                    close_timeout=0.6,
                    ping_interval=15,
                    ping_timeout=10,
                    max_queue=512,
                ) as ws:
                    while not self.stopping.is_set():
                        item = json.loads(ws.recv(timeout=6))["data"]
                        self._accept(item, stream, conn)
                        delay = 0.35
            except Exception as e:
                if self.stopping.is_set():
                    break
                with self.lock:
                    self.errors.append(
                        dict(
                            ms=now() + self.offset,
                            stream=stream,
                            conn=conn,
                            why=type(e).__name__,
                            detail=str(e)[:140],
                        )
                    )
                self.stopping.wait(delay)
                delay = min(delay * 2, 8)

    def _accept(self, item, stream, conn):
        require(item["s"] == self.symbol, "unexpected contract")
        tag = item["e"]
        event = int(item["E"])
        if tag == "depthUpdate" and stream == "public":
            row = dict(
                conn=conn,
                T=int(item["T"]),
                E=event,
                u=int(item["u"]),
                U=int(item["U"]),
                pu=int(item["pu"]),
                b=[[money(p), money(q)] for p, q in item["b"]],
                a=[[money(p), money(q)] for p, q in item["a"]],
            )
        elif tag == "markPriceUpdate" and stream == "market":
            row = dict(
                conn=conn,
                p=money(item["p"]),
                E=event,
                T=int(item["T"]),
                r=float(item["r"]),
            )
        elif tag == "kline" and stream == "market" and not self.monitor:
            bar = item["k"]
            if not bar["x"] or int(bar["t"]) not in (self.t - M, self.t):
                return
            row = dict(k=bar, E=event)
        elif tag == "aggTrade" and stream == "market" and not self.monitor:
            t = int(item["T"])
            if not self.t <= t < self.t + M:
                return
            row = [
                t,
                int(item["a"]),
                money(item["p"]),
                money(item["q"]),
                -1 if item["m"] else 1,
            ]
        else:
            raise ValueError("unexpected stream event")
        with self.lock:
            rx = now() + self.offset
            self.events[tag] = self.events.get(tag, 0) + 1
            if tag == "depthUpdate":
                self.depth.append(dict(**row, rx=rx))
            elif tag == "markPriceUpdate":
                self.marks.append(dict(**row, rx=rx))
            elif tag == "kline":
                self.closed[str(row["k"]["t"])] = dict(**row, rx=rx)
            elif len(self.trades) < 120000:
                self.trades.append(row + [event, rx, conn])

    def latest(self, after):
        with self.lock:
            return [x for x in self.marks if x["E"] > after], list(self.errors)

    def evidence(self):
        with self.lock:
            return dict(
                symbol=self.symbol,
                start=self.t,
                events=dict(self.events),
                errors=list(self.errors),
                trades=list(self.trades),
                closed=dict(self.closed),
                clock=self.clock,
                time=now() + self.offset,
            )

    def sample(self, t):
        """Freeze the submission view before sleeping until simulated arrival."""
        planned = t + F["scheduled_offset_ms"]
        wait_at(planned, self.offset)
        with self.lock:
            sent = now() + self.offset
            wall = time.monotonic_ns()
            prior = [q for q in self.depth if sent - 2000 <= q["rx"] <= sent]
            mark = next(
                (q for q in reversed(self.marks) if max(q["E"], q["rx"]) <= sent), None
            )
            old = prior[-1]["u"] if prior else None
        arrive = sent + F["latency_ms"]
        wait_at(arrive, self.offset)
        with self.lock:
            checked = now() + self.offset
            elapsed = (time.monotonic_ns() - wall) / 1e6
            # A packet decoded after the snapshot, in the same integer ms, is
            # conservatively placed strictly after submission in the replay.
            post = [
                dict(q, rx=max(sent + 1, q["rx"]))
                for q in self.depth
                if sent <= q["rx"] <= arrive and (old is None or q["u"] > old)
            ]
            errors = list(self.errors)
        frame = dict(
            symbol=self.symbol,
            planned=planned,
            sent=sent,
            arrive=arrive,
            checked=checked,
            elapsed=elapsed,
            clock=self.clock,
            mark=mark,
            depth=prior + post,
            errors=errors,
        )
        if abs(checked - sent - elapsed) > 25:
            frame["error"] = "clock jump"
        return frame


def confirms(closure, row):
    k = closure["k"]
    return (
        k["x"] is True
        and k["i"] == "1m"
        and int(k["t"]) == int(row[0])
        and int(k["T"]) == int(row[6])
        and int(k["n"]) == int(row[8])
        and all(
            float(k[key]) == float(row[ix])
            for key, ix in zip(
                ("o", "h", "l", "c", "v", "q", "V", "Q"), (1, 2, 3, 4, 5, 7, 9, 10)
            )
        )
    )


def closing_stream(s, day, ranking, end):
    """Observe the final signal bar. Only a public x=true kline is a closing event."""
    key = f"closes/{day}"
    if old := s.get(key):
        return old
    symbols = [r["symbol"] for r in ranking["rows"]]
    paths = "/".join(quote(k.lower(), safe="") + "@kline_1m" for k in symbols)
    url = "wss://fstream.binance.com/market/stream?streams=" + paths
    wait_at(end - 18000)
    saved = {}
    issues = []
    while now() < end + 4000 and len(saved) < len(symbols):
        try:
            with connect(url, open_timeout=5, close_timeout=0.5) as ws:
                while now() < end + 4000 and len(saved) < len(symbols):
                    ev = json.loads(ws.recv(timeout=3))["data"]
                    rx = now()
                    k = ev["k"]
                    if (
                        ev["s"] in symbols
                        and k["x"] is True
                        and k["s"] == ev["s"]
                        and int(k["T"]) + 1 == end
                        and int(k["t"]) == end - M
                        and int(ev["E"]) >= end - 1
                    ):
                        saved[ev["s"]] = dict(k=k, E=int(ev["E"]), rx=rx)
        except Exception as e:
            issues.append([now(), type(e).__name__])
            time.sleep(0.25)
    return s.put(key, dict(end=end, closed=saved, issues=issues))
