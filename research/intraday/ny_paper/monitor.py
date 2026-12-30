"""Live marks and published settlements, independent of the order path."""

from __future__ import annotations

import threading
from foundation import M, now, require, money
from streams import Feed
from ledger import accounts, funding_event, mark, risk_record
from window import get_legs


def posted(s, root):
    return [s.get(name)["event"] for name in s.keys(root + "/funds")]


def settle(api, s, root, k, origin, end):
    raw, proof = api.funds(k, origin, end)
    for x in raw:
        ev = funding_event(x)
        key = f"{root}/funds/{ev['time']}"
        if item := s.get(key):
            require(item["event"] == ev, "published funding revised")
        else:
            s.put(key, dict(event=ev, source=proof, row=x))
            print("SETTLED", root, ev, flush=True)
    return proof


def pending(s, root, origin, end):
    """Use the exchange-announced time, accepting sub-second settlement timestamps."""
    times = [z["time"] for z in posted(s, root)]
    announced = [s.get(q)["due"] for q in s.keys(root + "/due")]
    return sorted(
        t
        for t in announced
        if origin < t <= end and not any(abs(printed - t) < 30000 for printed in times)
    )


def announce(s, root, sample):
    if sample and sample["T"] > 0:
        key = f"{root}/due/{int(sample['T'])}"
        if s.get(key) is None:
            s.put(
                key,
                dict(due=int(sample["T"]), observed=sample["E"], received=sample["rx"]),
            )


def live_legs(s, root, origin):
    """Expose the current sealed IOC without waiting for delayed control prices."""
    legs = get_legs(s, root)
    known = {x["t"] for x in legs}
    for path in s.keys(root + "/book"):
        t = int(path.split("/")[-1])
        if t not in known:
            legs.append(dict(t=t, opening=t == origin, orders={"BOOK": s.get(path)}))
    return sorted(legs, key=lambda z: z["t"])


class Monitor:
    def __init__(self, api, s, root, ticket, capital, origin):
        self.api = api
        self.s = s
        self.root = root
        self.ticket = ticket
        self.symbol = ticket["symbol"]
        self.capital = capital
        self.origin = origin
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.worker, daemon=True)
        self.error = None

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.stop.set()
        self.thread.join(timeout=45)
        require(not self.thread.is_alive(), "mark monitor stalled")
        if self.error is not None and not any(exc):
            raise self.error

    def worker(self):
        try:
            self.track()
        except Exception as e:
            self.error = e
            print("MONITOR INTERRUPTED", type(e).__name__, str(e)[:150], flush=True)

    def track(self):
        s = self.s
        root = self.root
        origin = self.origin
        try:
            clock = self.api.sync()
        except Exception:
            # No fallback clock for orders. Monitor-only receipts can use local time.
            clock = dict(offset=0, uncertainty=None)
        offset = clock["offset"]
        staged = "temp/" + root + "/marks"
        item = s.get(staged) or {}
        bucket = item.get("minute")
        rows = item.get("marks", [])
        if bucket and s.get(f"{root}/marks/{bucket}"):
            bucket = None
            rows = []
        last = rows[-1][0] if rows else origin - 1
        funding_check = refresh = save = due = backup = 0
        holdings = {}
        last_mark = None
        problem = None
        lost = 0
        errors = []

        def seal():
            if rows:
                key = f"{root}/marks/{bucket}"
                if s.get(key) is None:
                    s.put(
                        key,
                        dict(
                            minute=bucket, clock=clock, marks=rows, errors=errors[-4:]
                        ),
                    )

        with Feed(self.symbol, origin, clock, monitor=True) as feed:
            while not self.stop.wait(0.5):
                n = now() + offset
                batch, errors = feed.latest(last)
                if n - last > 7000 and n >= backup and n >= origin:
                    backup = n + 15000
                    try:
                        a, m = self.api.get(
                            "premiumIndex", symbol=self.symbol, timeout=4, tries=1
                        )
                        if int(a["time"]) > last:
                            batch.append(
                                dict(
                                    E=int(a["time"]),
                                    p=money(a["markPrice"]),
                                    T=int(a["nextFundingTime"]),
                                    rx=m["received"] + offset,
                                    conn=0,
                                )
                            )
                    except Exception as e:
                        problem = str(e)[:150]
                for z in sorted(batch, key=lambda q: q["E"]):
                    if (
                        z["E"] < origin
                        or z["E"] <= last
                        or z["E"] > now() + offset + 1000
                    ):
                        continue
                    if z["T"] != due:
                        announce(s, root, z)
                        due = z["T"]
                    minute = z["E"] // M * M
                    if minute != bucket:
                        seal()
                        bucket = minute
                        rows = []
                    if z["E"] - last > 3000:
                        lost += 1
                    last = z["E"]
                    rows.append([last, z["p"], z["rx"], z["T"], z["conn"]])
                    last_mark = z
                if n >= origin and n >= funding_check:
                    try:
                        # Poll shortly after each UTC hour and while a bill is pending.
                        settle(self.api, s, root, self.symbol, origin, now())
                        outstanding = pending(s, root, origin, now())
                        funding_check = (
                            now() + 45000
                            if outstanding
                            else (now() // 3600000 + 1) * 3600000 + 7500
                        )
                        problem = None
                    except Exception as e:
                        problem = str(e)[:150]
                        funding_check = n + 45000
                    refresh = 0
                if n >= refresh:
                    legs = live_legs(s, root, origin)
                    holdings = accounts(
                        self.capital, self.ticket, legs, posted(s, root)
                    )
                    refresh = n + 3000
                if n >= save:
                    if rows:
                        s.put(staged, dict(minute=bucket, marks=rows), replace=True)
                    levels = (
                        {m: mark(x, last_mark["p"]) for m, x in holdings.items()}
                        if last_mark
                        else {}
                    )
                    s.put(
                        "live_mark",
                        dict(
                            root=root,
                            time=n,
                            last=last_mark,
                            stale=not last_mark or n - last > 5000,
                            marks=levels,
                            gaps=lost,
                            errors=errors[-2:],
                            funding_issue=problem,
                            accounts=holdings,
                            pending=pending(s, root, origin, n),
                        ),
                        replace=True,
                    )
                    save = n + 5000
            seal()


def realtime_marks(s, root, include_staged=False):
    """Deduplicate by exchange event time. Prefer permanently sealed data."""
    rows = {}
    if include_staged:
        v = s.get("temp/" + root + "/marks") or {}
        rows.update({r[0]: r[1] for r in v.get("marks", [])})
    for key in s.keys(root + "/marks"):
        for r in s.get(key)["marks"]:
            rows[r[0]] = r[1]
    return sorted(rows.items())


def price_check(api, s, root, ticket, start, end):
    """Independent 1m mark bars. Never use these to infer an execution."""
    last = (end // M + 1) * M
    key = root + "/audit_marks"
    if saved := s.get(key):
        require(saved["last"] == last, "different final time")
        return saved
    from streams import wait_at

    wait_at(last + 15000)
    bars = []
    sources = []
    t = start
    while t < last:
        nxt = min(t + 1000 * M, last)
        data, proof = api.bars(ticket["symbol"], t, nxt, marks=True)
        sources.append(proof)
        bars.extend([[int(r[0]), *map(float, r[1:5])] for r in data])
        t = nxt
    return s.put(
        key,
        dict(
            last=last,
            bars=bars,
            proof=sources,
            expected=(last - start) // M,
            complete=len(bars) == (last - start) // M,
        ),
    )


def assess(trade, marks, official):
    """Check all captured marks. On full minutes under constant exposure also test
    the official high/low against the equity ledger, independent of the live feed.
    The exact order of extremes within that minute is unobservable.
    """
    live = risk_record(trade, marks)
    if not trade["opened"]:
        return dict(
            **live, official=live.copy(), gaps=0, widest_ms=0, partial_unknown=False
        )
    require(trade["end"] is not None, "unclosed position")
    start, end = trade["start"], trade["end"]
    stamps = [start] + [t for t, _ in marks if start <= t <= end] + [end]
    intervals = [v - u for u, v in zip(stamps, stamps[1:])]
    product = marks.copy()
    changes = [x["t"] for x in trade["moves"] if x["kind"] != "funding"]
    for t, op, hi, lo, cl in official["bars"]:
        if t < start or t + M > end or any(t < d < t + M for d in changes):
            continue
        a, b = (hi, lo) if trade["side"] == 1 else (lo, hi)
        product.extend([(t, op), (t + 500, a), (t + M - 2, b), (t + M - 1, cl)])
    bound = risk_record(trade, sorted(product))
    trouble = (
        not official["complete"]
        or (not live["count"])
        or intervals[0] > 5000
        or intervals[-1] > 5000
    )
    return dict(
        **live,
        official=bound,
        gaps=sum(q > 3000 for q in intervals),
        widest_ms=max(intervals),
        partial_unknown=trouble,
    )


def close_report(s, root, capital, ticket, legs, origin, official):
    balances = accounts(capital, ticket, legs, posted(s, root))
    require(all(v["left"] == 0 for v in balances.values()), "uncleared exposure")
    marks = realtime_marks(s, root)
    risk = {m: assess(a, marks, official) for m, a in balances.items()}
    end = max((a["end"] or origin) for a in balances.values())
    due = pending(s, root, origin, end)
    blocked = []
    result = {}
    for m, tr in balances.items():
        check = risk[m]
        result[m] = tr["cash"]
        if check["ruin"] or check["official"]["ruin"]:
            result[m] = 0.0
        if check["stop"] or check["official"]["stop"] or check["partial_unknown"]:
            blocked.append(m)
    return dict(
        accounts=balances,
        risk=risk,
        finished=now(),
        closing=result,
        blocked=blocked,
        pending=due,
        legs=len(legs),
        funding=posted(s, root),
    )
