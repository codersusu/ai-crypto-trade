"""Public order-book capture for primary settlement and independent execution diagnostics.

For short, predefined observation windows, align the public incremental depth
stream with a REST snapshot. Compare crossing the spread to waiting in the
visible queue. The exchange never receives instructions.
"""

import asyncio
import json
from collections import deque
from math import ceil, floor, fsum, isfinite
from statistics import median
from urllib.parse import quote

from websockets.asyncio.client import connect as socket
from websockets.exceptions import WebSocketException

from . import BOOKS, HOUR
from .bookfill import DELAY_MS, DEPTH_AT, FRESH_MS, MODEL, split
from .ledger import Incomplete
from .market import hourly, positive

PASSIVE_MS = 30000
WARM_UP = 45
SOCKET_ERRORS = (WebSocketException, OSError, TimeoutError, Incomplete, KeyError, ValueError, TypeError)


def children(intents, index):
    return {name: [(o, q) for o in rows if (q := split(o).get(index))] for name, rows in intents.items()}


class Depth:
    """The snapshot is only a starting point. Refuse gaps or unproven price levels."""

    def __init__(self):
        self.buffer = deque(maxlen=256)
        self.seq = self.anchor = None
        self.ready = False
        self.gaps = 0
        self.received = 0
        self.at = 0

    def pin(self, snapshot):
        self.seq = self.anchor = snapshot["seq"]
        self.ready = False
        self.bid = dict(snapshot["bids"])
        self.ask = dict(snapshot["asks"])
        self.floor = min(self.bid)
        self.ceiling = max(self.ask)
        for msg, received in tuple(self.buffer):
            if self.seq is None:
                break
            self.apply(msg, received)

    def push(self, msg, received):
        self.buffer.append((msg, received))
        if self.seq is not None:
            self.apply(msg, received)

    def reset(self):
        self.gaps += 1
        self.seq = None
        self.ready = False

    def apply(self, msg, received):
        end = int(msg["u"])
        if end < self.seq or (self.ready and end == self.seq):
            return
        prev = int(msg["pu"])
        if (self.ready and prev != self.seq) or (
            not self.ready and not (int(msg["U"]) <= self.seq <= end or prev == self.seq)
        ):
            self.reset()
            return
        for side, updates in ((self.bid, msg["b"]), (self.ask, msg["a"])):
            for p, v in updates:
                px, qty = positive(p), float(v)
                if not isfinite(qty) or qty < 0:
                    self.reset()
                    return
                if self.floor <= px <= self.ceiling:
                    if qty:
                        side[px] = qty
                    else:
                        side.pop(px, None)
        if not self.bid or not self.ask or max(self.bid) >= min(self.ask):
            self.reset()
            return
        self.seq, self.ready, self.at, self.received = end, True, int(msg["T"]), received

    def snapshot(self, now):
        if not self.ready or not -250 <= now - self.at <= FRESH_MS or not self.received <= now:
            return None
        return dict(
            bids=sorted(self.bid.items(), reverse=True)[:10],
            asks=sorted(self.ask.items())[:10],
            exchange=self.at,
            received=self.received,
            seq=self.seq,
            anchor=self.anchor,
            gaps=self.gaps,
            observed=now,
        )


class Prints:
    def __init__(self):
        self.last = None
        self.first = None
        self.broken = False
        self.rows = []

    def push(self, msg, received):
        idx = int(msg["a"])
        if self.last is not None:
            if self.last == idx:
                return
            if idx != self.last + 1:
                self.broken = True
        else:
            self.first = idx
        self.last = idx
        t = int(msg["T"])
        qty = float(msg.get("nq", msg["q"]))
        if (
            not isfinite(qty)
            or not 0 <= qty <= positive(msg["q"]) + 1e-9
            or not -250 <= received - t <= 3000
        ):
            self.broken = True
            return
        self.rows.append([t, idx, positive(msg["p"]), qty, bool(msg["m"]), received])


def child_stats(order, qty, arrival, active, trades):
    """Aggressive ten-level walk and two explicit passive queue assumptions."""
    sign = 1 if order["delta"] > 0 else -1
    z = dict(symbol=order["symbol"], size=qty, ref=order["ref"], side=sign, state="gap")
    if (
        not arrival
        or not active
        or arrival["gaps"] != active["gaps"]
        or arrival["anchor"] != active["anchor"]
    ):
        return z
    start = active["observed"]
    if not DELAY_MS <= start - arrival["observed"] <= DELAY_MS + 500:
        return z
    mid = (arrival["bids"][0][0] + arrival["asks"][0][0]) / 2
    bid, ask = active["bids"][0][0], active["asks"][0][0]
    levels = active["asks" if sign > 0 else "bids"]
    limit, ahead = active["bids" if sign > 0 else "asks"][0]
    minimum = order["threshold"] if order["side"] == "add" else 0
    z.update(
        mid=mid,
        spread=(ask - bid) * 20000 / (ask + bid),
        delay=start - arrival["observed"],
        age=start - active["exchange"],
        limit=limit,
        ahead=ahead,
        aggressive=0.0,
        passive=False,
    )
    if qty + 1e-12 < order["min_qty"] or qty * (ask + bid) / 2 < minimum - 1e-8:
        z.update(state="minimum")
        return z
    step = order["step"]

    def rounded(u):
        return min(qty, floor(max(0, u) / step + 1e-8) * step)

    available = rounded(fsum(v for _, v in levels))
    rest, spent = available, 0
    for px, size in levels:
        take = min(size, rest)
        spent += take * px
        rest -= take
        if rest < 1e-12:
            break
    price = spent / available if available > 0 else None
    z.update(
        state="ok",
        aggressive=available,
        px=price,
        slip=sign * (price / mid - 1) * 10000 if price else None,
    )
    if trades is None:
        return z
    if qty * limit < minimum - 1e-8:
        z.update(passive=True, lower=0, upper=0, passive_min=True)
        return z
    lower = upper = volume = 0.0
    first = complete = None
    for t, _, p, v, buyer_maker, _ in trades:
        if not start < t <= start + PASSIVE_MS or buyer_maker != (sign > 0) or (p - limit) * sign > 0:
            continue
        volume += v
        upper = rounded(volume)
        lower = rounded(volume - ahead)
        if lower > 0 and first is None:
            first = t - start
        if lower + step * 1e-6 >= qty and complete is None:
            complete = t - start
    z.update(passive=True, lower=lower, upper=upper, through=volume, first=first, complete=complete)
    return z


class Capture:
    """One bounded observation, shared by all independent accounts."""

    def __init__(self, api, keys):
        self.api = api
        self.books = {k: Depth() for k in keys}
        self.prints = {k: Prints() for k in keys}
        self.live = set()
        self.offline = set()
        self.mark_reader = None
        self.f_marks = None

    def ms(self):
        return int(self.api.now() * 1000)

    async def stream(self, market):
        section, stream = ("market", "aggTrade") if market else ("public", "depth@500ms")
        tail = "/".join(quote(k.lower(), safe="") + "@" + stream for k in sorted(self.books))
        url = "wss://fstream.binance.com/" + section + "/stream?streams=" + tail
        try:
            async with socket(
                url,
                open_timeout=9,
                close_timeout=2,
                max_size=1048576,
                max_queue=128,
                ping_interval=12,
                ping_timeout=9,
            ) as ws:
                self.live.add(section)
                async for raw in ws:
                    r = json.loads(raw)["data"]
                    k = r["s"]
                    if market and r["e"] == "aggTrade":
                        self.prints[k].push(r, self.ms())
                    elif not market and r["e"] == "depthUpdate":
                        self.books[k].push(r, self.ms())
        except SOCKET_ERRORS:
            pass
        finally:
            self.offline.add(section)

    async def pin(self, k):
        try:
            snapshot = await self.api.depth(k, 100)
            self.books[k].pin(snapshot)
        except (Incomplete, KeyError, ValueError):
            self.books[k].reset()

    async def ready(self, at):
        while self.ms() < at - 1200:
            if "public" in self.offline:
                return
            if "public" in self.live:
                keys = [k for k, d in self.books.items() if d.seq is None]
                if keys:
                    await self.api.many(keys, self.pin)
            await asyncio.sleep(0.8)

    async def wait(self, t):
        while t > self.ms():
            await asyncio.sleep(min(0.25, (t - self.ms()) / 1000))

    def levels(self, t):
        if "public" in self.offline:
            return {}
        return {k: d.snapshot(t) for k, d in self.books.items()}

    async def observe(self, at):
        jobs = [asyncio.create_task(self.stream(market)) for market in (False, True)]
        try:
            try:
                async with asyncio.timeout(max(0.01, (at - self.ms() - 1000) / 1000)):
                    await self.ready(at)
            except TimeoutError:
                pass
            await self.wait(at)
            entry = self.ms()
            a = self.levels(entry) if 0 <= entry - at <= 1000 else {}
            if self.mark_reader:
                self.f_marks = dict(at=entry, values=self.mark_reader(entry / 1000))
            feed = "market" in self.live
            await self.wait(entry + DELAY_MS)
            action = self.ms()
            b = self.levels(action)
            await self.wait(action + PASSIVE_MS + 3000)
            source = {}
            for k, tape in self.prints.items():
                usable = (
                    feed and "market" not in self.offline and not tape.broken and tape.last is not None
                )
                hits = None
                if usable and b.get(k):
                    buy = b[k]["bids"][0][0]
                    sell = b[k]["asks"][0][0]
                    hits = [
                        r
                        for r in tape.rows
                        if action < r[0] <= action + PASSIVE_MS
                        and ((r[4] and r[2] <= buy) or (not r[4] and r[2] >= sell))
                    ]
                source[k] = dict(
                    arrival=a.get(k),
                    active=b.get(k),
                    trades=hits,
                    first=tape.first,
                    last=tape.last,
                    resync=self.books[k].gaps,
                )
            return source
        finally:
            for task in jobs:
                task.cancel()
            await asyncio.gather(*jobs, return_exceptions=True)


def evaluate_child(order, q, z):
    return child_stats(order, q, z["arrival"], z["active"], z["trades"])


async def probe(db, api, s, mark_reader=None):
    now = api.now()
    t = hourly(now)
    if s["last_ts"] != t or not s["pending"]:
        return
    for j, offset in enumerate(DEPTH_AT):
        if not t + offset - WARM_UP <= now < t + offset - 4 or db.has("probe", t, str(j)):
            continue
        orders = children(s["pending"], j)
        keys = {o["symbol"] for rows in orders.values() for o, _ in rows}
        if not keys:
            continue
        capture = Capture(api, keys)
        # A previous slot may have opened a position not requested in this
        # slot. Inspect the entire committed window of each active account.
        adding = {
            name
            for name, rows in orders.items()
            if any(o.get("model") == MODEL and o["side"] == "add" for o, _ in rows)
        }
        if mark_reader and adding:
            need = set()
            for name in adding:
                need.update(s["books"][name]["qty"])
                need.update(o["symbol"] for o in s["pending"][name] if not o["reason"])
            capture.mark_reader = lambda at: mark_reader(need, at)
        src = await capture.observe((t + offset) * 1000)
        data = {
            name: [evaluate_child(o, q, src[o["symbol"]]) for o, q in rows]
            for name, rows in orders.items()
        }
        with db.atomic():
            db.add("probe", t, data, str(j), api.now())
            db.add("probe_inputs", t, src, str(j), api.now())
            if capture.f_marks is not None:
                db.add("f_marks", t, capture.f_marks, str(j), api.now())
        return


def percentile(rows, q=0.95):
    return sorted(rows)[ceil(q * len(rows)) - 1] if rows else None


def quality(requests, observations):
    """Preserve misses in every planned denominator. Passive and taker are alternatives."""
    expected = sum(len(split(o)) for o in requests)
    intended = fsum(abs(o["delta"]) * o["ref"] for o in requests)
    confirmed = [r for r in observations if r["state"] != "gap"]
    crosses = [r for r in confirmed if r["aggressive"] > 0]
    passive = [r for r in confirmed if r["passive"]]
    amount = fsum(r["aggressive"] * r["ref"] for r in crosses)
    slips = [r["slip"] for r in crosses]
    cost = fsum(r["side"] * r["aggressive"] * (r["px"] - r["mid"]) for r in crosses)
    notional = fsum(r["aggressive"] * r["px"] for r in crosses)

    def ratio(rows, key):
        return fsum(r[key] * r["ref"] for r in rows) / intended if intended else None

    return dict(
        count=expected,
        seen=len(confirmed),
        unknown=expected - len(confirmed),
        active=amount,
        crossed_notional=notional,
        min_reject=sum(r["state"] == "minimum" for r in confirmed),
        coverage=ratio(confirmed, "size"),
        ratio=ratio(crosses, "aggressive"),
        p50=median(slips) if slips else None,
        p95=percentile(slips),
        latency=percentile([r["delay"] for r in confirmed]),
        age=percentile([r["age"] for r in confirmed]),
        passive_seen=len(passive),
        passive_coverage=ratio(passive, "size"),
        lower=ratio(passive, "lower"),
        upper=ratio(passive, "upper"),
        first=percentile([r["first"] for r in passive if r.get("first") is not None]),
        complete=percentile([r["complete"] for r in passive if r.get("complete") is not None]),
        timeout=sum(r.get("complete") is None for r in passive if not r.get("passive_min")),
        passive_min=sum(bool(r.get("passive_min")) for r in passive),
        costs={str(rate): cost + notional * rate / 10000 for rate in (2, 5, 10)} if crosses else {},
    )


def diagnostics(db, day):
    lo, hi = day + HOUR, day + 2 * HOUR
    orders = db.recent("intent", lo, hi)
    sampled = db.recent("probe", lo, hi)
    return {
        name: quality(
            [o for _, _, b in orders for o in b.get(name, []) if not o["reason"]],
            [r for _, _, b in sampled for r in b.get(name, [])],
        )
        for name in BOOKS
    }
