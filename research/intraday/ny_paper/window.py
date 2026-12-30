"""Capture the IOC timeline independently of post-minute research controls."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, wait
from foundation import F, M, require, now, stamp
from streams import Feed, wait_at
from execution import MODELS, book, controls, paired, requested
from comparator import observe


def opening_sizes(ticket, capital):
    return {m: requested(ticket["info"], ticket["close"], capital[m]) for m in MODELS}


def prefix(day, shadow=False):
    return ("shadow/" if shadow else "session/") + str(day)


def fresh(api, ticket):
    catalog, proof = api.info()
    info = ticket["info"]
    v = catalog.get(ticket["symbol"])
    require(v and v["ioc"] and v["expiry"] > now(), "venue unavailable")
    for key in (
        "onboard",
        "step",
        "tick",
        "minimum",
        "maximum",
        "floor",
        "up",
        "down",
        "min_price",
        "max_price",
    ):
        require(v[key] == info[key], "contract specification changed: " + key)
    return dict(info=v, evidence=proof)


def save_tape(s, root, t, ws):
    try:
        wait_at(t + M + 1800)
        s.put(f"{root}/tape/{t}", ws.evidence())
    finally:
        ws.__exit__()


def live_frame(api, ticket, t):
    """No REST book substitutions after a disconnect or a missed action."""
    k = ticket["symbol"]
    planned = t + F["scheduled_offset_ms"]
    fail = dict(symbol=k, planned=planned)
    ws = None
    try:
        require(now() <= planned + F["max_lateness_ms"], "missed sample")
        contract = fresh(api, ticket)
        clock = api.sync()
        require(
            now() + clock["offset"] <= planned + F["max_lateness_ms"],
            "late verification",
        )
        ws = Feed(k, t, clock)
        ws.__enter__()
        frame = ws.sample(t)
        frame["contract"] = contract
        return frame, ws
    except Exception as e:
        if ws:
            ws.stop()
        return dict(**fail, error=str(e)[:200], attempted=now()), None


def capture_one(api, s, root, t, ticket, size, opening, first, pool):
    side = ticket["side"] * (1 if opening else -1)
    intent = dict(
        symbol=ticket["symbol"], t=t, opening=opening, first=first, side=side, lots=size
    )
    name = f"{root}/intent/{t}"
    if s.get(name) is None:
        s.put(name, intent)
    else:
        require(s.get(name) == intent, "BOOK intent differs on restart")
    fkey = f"{root}/frame/{t}"
    bkey = f"{root}/book/{t}"
    frame = s.get(fkey)
    tape = None
    if frame is None:
        wait_at(t - 18000)
        frame, ws = live_frame(api, ticket, t)
        s.put(fkey, frame)
        if ws:
            if first:
                tape = pool.submit(save_tape, s, root, t, ws)
            else:
                ws.stop()
    x = book(ticket["info"], ticket["close"], size, side, opening, frame)
    prior = s.get(bkey)
    if prior is None:
        s.put(bkey, x)
        print(
            "IOC",
            root,
            stamp(t),
            ticket["symbol"],
            x["status"],
            x["lots"],
            "of",
            size,
            "px",
            x["price"],
            "cost bp",
            x.get("quote_cost_bp"),
            x.get("problem", ""),
            flush=True,
        )
    else:
        require(x == prior, "BOOK replay mismatch")
    return x, tape


def book_path(api, s, root, t0, ticket, size, opening, shadow=False):
    """A slow historical API must never postpone the next live reduction."""
    if size <= 0:
        # The two research accounts may still need a signed tape on exit
        # when the opening IOC was unfilled or missed. No synthetic BOOK order.
        if not s.get(f"{root}/tape/{t0}") and now() < t0:
            wait_at(t0 - 18000)
            try:
                clock = api.sync()
                ws = Feed(ticket["symbol"], t0, clock)
                ws.__enter__()
                save_tape(s, root, t0, ws)
            except Exception as e:
                print("TAPE", root, type(e).__name__, flush=True)
        return
    t = t0
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = None
        while size > 0:
            x, job = capture_one(api, s, root, t, ticket, size, opening, t == t0, pool)
            if job:
                future = job
            size -= x["lots"]
            if opening or shadow:
                break
            t += F["retry_minutes"] * M
        if future:
            future.result()


def collect_one(api, s, root, t, ticket, sizes, opening, first):
    """Completed minute replay for both separate cash accounts and matched sizes."""
    key = f"{root}/leg/{t}"
    prior = s.get(key)
    if prior is not None:
        require(
            prior["sizes"] == sizes
            and prior["opening"] == opening
            and prior["first"] == first,
            "changed control position",
        )
        return prior
    wait_at(t + M + 2300)
    obskey = f"{root}/obs/{t}"
    obs = s.get(obskey)
    if obs is None:
        live = s.get(f"{root}/tape/{t}")
        obs = s.put(obskey, observe(api, ticket["symbol"], t, first, live))
    side = ticket["side"] * (1 if opening else -1)
    info = ticket["info"]
    ref = ticket["close"]
    orders = {}
    match = None
    if sizes["BOOK"]:
        actual = s.get(f"{root}/book/{t}")
        require(actual and actual["intent"] == sizes["BOOK"], "no sealed BOOK evidence")
        orders["BOOK"] = actual
        match = paired(info, ref, actual, obs, opening, first)
    for m in MODELS[1:]:
        if sizes[m]:
            orders[m] = controls(m, info, ref, sizes[m], side, opening, obs, first)
    leg = dict(
        t=t, opening=opening, first=first, sizes=sizes, orders=orders, matched=match
    )
    print(
        "LEDGER",
        root,
        stamp(t),
        [(m, x["lots"], x["status"]) for m, x in orders.items()],
        "qty",
        match.get("rates") if match else None,
        "cost bp",
        match.get("cost_bp") if match else None,
        "prints",
        obs.get("ws_equals_rest"),
        flush=True,
    )
    return s.put(key, leg)


def execute(api, s, root, t0, ticket, sizes, opening, shadow=False):
    """Re-enter the same window safely after restart. Never re-send missing history."""
    t = t0
    remaining = sizes.copy()
    legs = []
    with ThreadPoolExecutor(max_workers=1) as pool:
        fast = pool.submit(
            book_path, api, s, root, t0, ticket, sizes["BOOK"], opening, shadow
        )
        while any(remaining.values()):
            # A reduction at t+60.5s must happen even while pricing t's VWAP.
            wait_at(t + M + 2300)
            # On recovery an already saved minute can be ready before the
            # independent IOC thread has reconstructed the corresponding fill.
            # Wait only for this order, never for a future reduction.
            if remaining["BOOK"]:
                key = f"{root}/book/{t}"
                while not s.path(key).is_file() and not fast.done():
                    wait([fast], timeout=0.05)
                if fast.done():
                    fast.result()
                require(
                    s.path(key).is_file(), "IOC timeline ended before the current leg"
                )
            elif fast.done():
                fast.result()
            leg = collect_one(
                api, s, root, t, ticket, remaining.copy(), opening, t == t0
            )
            legs.append(leg)
            for m, x in leg["orders"].items():
                remaining[m] -= x["lots"]
            if opening or shadow:
                break
            t += F["retry_minutes"] * M
        fast.result()
    return legs


def get_legs(s, root):
    return [s.get(k) for k in s.keys(root + "/leg")]
