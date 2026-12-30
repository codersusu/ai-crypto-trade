"""Pure functions. BOOK has no argument for a future bar or future prints."""

from __future__ import annotations

import math

from foundation import F, M, Invalid, money, require

MODELS = ("BOOK", "MINUTE", "FLOW")
BP = 1e-4


def units(q, step):
    return int(math.floor(q / step + 1.0e-10))


def minimum(info):
    return max(
        info["floor"], F["floor_usdt"].get(info["symbol"], F["floor_usdt"]["other"])
    )


def requested(info, ref, cash):
    require(cash >= 0, "negative account")
    return units(cash * F["budget"] / money(ref), info["step"])


def grid(info, qty, ref, opening):
    """Integer lots which can be submitted. No withdrawal of a small partial fill."""
    lot = info["step"]
    bounded = min(int(qty), units(info["maximum"], lot))
    if bounded <= 0 or bounded * lot + 1e-10 < info["minimum"]:
        return 0
    if opening and bounded * lot * ref + 1e-9 < minimum(info):
        return 0
    return bounded


def fill(model, info, intent, cap, done, price, side, reason=None, **meta):
    require(
        side in (-1, 1) and 0 <= done <= cap <= intent and (done == 0 or price > 0),
        "invalid simulated fill",
    )
    qty = done * info["step"]
    nominal = price * qty if done else 0.0
    charge = F["taker_bp"] * BP * nominal
    friction = 0.0 if model in ("BOOK", "TOP") else F["extra_proxy_bp"] * BP * nominal
    status = reason or (
        "unfilled" if not done else "partial" if done < intent else "filled"
    )
    return dict(
        model=model,
        status=status,
        side=side,
        intent=intent,
        cap=cap,
        lots=done,
        qty=qty,
        price=price if done else None,
        notional=nominal,
        commission=charge,
        extra=friction,
        paid=charge + friction,
        **meta,
    )


def absent(model, info, intent, side, why):
    return fill(model, info, intent, 0, 0, None, side, "missing", problem=why)


def at(frame, t):
    """Use only the latest exchange update known at the stated client cutoff."""
    rows = [d for d in frame["depth"] if max(d["rx"], d["T"], d["E"]) <= t]
    require(bool(rows), "no timely quote")
    q = max(rows, key=lambda v: (v["rx"], v["u"]))
    require(t - min(q["rx"], q["T"], q["E"]) <= F["stale_ms"], "stale quote")
    require(q["a"] and q["b"] and q["a"][0][0] > q["b"][0][0], "empty or crossed book")
    for mult, key in [(1, "a"), (-1, "b")]:
        levels = q[key]
        require(
            len(levels) <= F["book_levels"]
            and all(p > 0 and n > 0 for p, n in levels)
            and all((v[0] - u[0]) * mult > 0 for u, v in zip(levels, levels[1:])),
            "invalid levels",
        )
    return q


def mid(q):
    return 0.5 * (q["a"][0][0] + q["b"][0][0])


def book(info, ref, intent, side, opening, frame):
    """One aggressive limit IOC. The counterfactual is bounded by the observed 20 levels."""
    try:
        require(frame["symbol"] == info["symbol"], "foreign quote")
        require(not frame.get("error"), frame.get("error", ""))
        a = frame["sent"]
        b = frame["arrive"]
        require(
            0 <= a - frame["planned"] <= F["max_lateness_ms"]
            and b == a + F["latency_ms"],
            "missed sample",
        )
        require(0 <= frame["checked"] - b <= F["max_lateness_ms"], "missed arrival")
        clock = frame["clock"]
        require(
            abs(clock["offset"]) < F["max_clock_error_ms"]
            and clock["uncertainty"] <= F["max_clock_error_ms"],
            "clock",
        )
        mark = frame["mark"]
        require(
            mark is not None
            and max(mark["E"], mark["rx"]) <= a
            and a - min(mark["E"], mark["rx"]) <= 5000,
            "stale mark",
        )
        q0 = at(frame, a)
        q1 = at(frame, b)
        require(q0["conn"] == q1["conn"] and q0["u"] <= q1["u"], "socket changed")
        require(
            not any(
                a < v["ms"] <= b and v["stream"] == "public"
                for v in frame.get("errors", [])
            ),
            "stream dropped",
        )
        chain = [
            q
            for q in frame["depth"]
            if q0["rx"] <= q["rx"] <= q1["rx"] and q0["u"] <= q["u"] <= q1["u"]
        ]
        require(
            all(
                p["u"] == q["pu"] and p["u"] < q["u"] and p["conn"] == q["conn"]
                for p, q in zip(chain, chain[1:])
            ),
            "discontinuous depth",
        )
        require(
            bool(chain) and chain[0]["u"] == q0["u"] and chain[-1]["u"] == q1["u"],
            "unverified depth",
        )
    except Invalid as err:
        return absent("BOOK", info, intent, side, str(err))
    k = "a" if side == 1 else "b"
    step = info["step"]
    origin = mid(q0)
    arrival = mid(q1)
    bound = money(mark["p"]) * (info["up"] if side == 1 else info["down"])
    raw = (
        min(q0[k][-1][0], bound, info["max_price"])
        if side == 1
        else max(q0[k][-1][0], bound, info["min_price"])
    )
    limit = (
        math.floor(raw / info["tick"] + 1e-9)
        if side == 1
        else math.ceil(raw / info["tick"] - 1e-9)
    ) * info["tick"]
    cap = grid(info, intent, ref, opening)
    if opening and cap * step * limit + 1e-8 < minimum(info):
        cap = 0
    accepted = 0
    levels = []
    supply = 0
    for px, size in q1[k]:
        if (px - limit) * side > info["tick"] * 1.0e-6:
            break
        count = units(size, step)
        supply += count
        n = min(cap - accepted, count)
        if n > 0:
            levels.append([px, n])
            accepted += n
    px = sum(p * n for p, n in levels) / accepted if accepted else None
    top0 = q0[k][0]
    top1 = q1[k][0]
    topcap = cap if side * (top0[0] - limit) <= info["tick"] * 1.0e-6 else 0
    if opening and topcap * step * top0[0] + 1e-8 < minimum(info):
        topcap = 0
    strict = (
        min(topcap, units(min(top0[1], top1[1]), step))
        if (top1[0] - top0[0]) * side <= 0
        else 0
    )
    top = fill("TOP", info, intent, topcap, strict, top0[0], side)
    # Components below add exactly to total cost, using the same denominator.
    lag = side * (arrival - origin) / origin / BP
    half = side * (top1[0] - arrival) / origin / BP
    impact = side * (px - top1[0]) / origin / BP if accepted else None
    total = (
        side * (px - origin) / origin / BP + F["taker_bp"] * px / origin
        if accepted
        else None
    )
    return fill(
        "BOOK",
        info,
        intent,
        cap,
        accepted,
        px,
        side,
        "minimum" if not cap else None,
        midpoint=origin,
        arrival_mid=arrival,
        offer=top0[0],
        arrival_offer=top1[0],
        limit=limit,
        bid=q0["b"][0][0],
        ask=q0["a"][0][0],
        supply=supply,
        levels=levels,
        order_age=a - q0["T"],
        arrival_age=b - q1["T"],
        submit_lag=a - frame["planned"],
        network_lag=q0["rx"] - q0["E"],
        wait_bp=lag,
        spread_bp=half,
        impact_bp=impact,
        quote_cost_bp=total,
        commission_bp=F["taker_bp"] * px / origin if accepted else None,
        top=top,
        quote_id=q0["u"],
        arrival_id=q1["u"],
        sent=a,
        arrival=b,
    )


def volume(bar, side=0):
    v, q, b, bq = map(float, (bar[5], bar[7], bar[9], bar[10]))
    require(0 <= b <= v + 1.0e-7 and 0 <= bq <= q + 1.0e-5, "negative side volume")
    if side > 0:
        v, q = b, bq
    if side < 0:
        v, q = v - b, q - bq
    return (v, q / v) if v > 1.0e-10 and q > 0 else (0.0, None)


def controls(model, info, ref, intent, side, opening, obs, first):
    """Executed only once the entire exchange minute is observable."""
    require(model in MODELS[1:], "invalid model")
    if obs.get("error"):
        return absent(model, info, intent, side, obs["error"])
    t = obs["start"]
    require(obs["finalized"] >= t + M, "bar not closed")
    prev, bar = obs["bars"]
    require(int(prev[0]) == t - M and int(bar[0]) == t, "misordered bar")
    step = info["step"]
    signed = model == "FLOW"
    v0, _ = volume(prev, side if signed and not first else 0)
    share = F["flow_share"] if signed else F["minute_share"]
    cap = grid(info, min(intent, units(v0 * share, step)), ref, opening)
    if signed and first:
        if obs.get("trade_error"):
            return absent(model, info, intent, side, obs["trade_error"])
        tape = [
            a
            for a in obs["trades"]
            if a[4] == side and t + F["scheduled_offset_ms"] <= a[0] < t + M
        ]
        v = math.fsum(a[3] for a in tape)
        lots = min(cap, units(v * share, step))
        use = lots * step / share
        cost = 0.0
        last = None
        if lots:
            for a in tape:
                qty = min(use, a[3])
                cost += qty * a[2]
                use -= qty
                last = a[0]
                if use <= 1.0e-9:
                    break
            require(abs(use) < max(1.0e-6, 1.0e-10 * v), "incomplete signed quantity")
        px = cost / (lots * step / share) if lots else None
    else:
        v, px = volume(bar, side if signed else 0)
        lots = min(cap, units(v * share, step))
        last = t + M - 1 if lots else None
    return fill(
        model,
        info,
        intent,
        cap,
        lots,
        px,
        side,
        ("minimum" if not cap else None),
        prev_volume=v0,
        volume=v,
        last=last,
    )


def paired(info, ref, actual, obs, opening, first):
    """Compare equal intentions, independent of how the three accounts compound."""
    intent = actual["intent"]
    side = actual["side"]
    refs = {
        m: controls(m, info, ref, intent, side, opening, obs, first) for m in MODELS[1:]
    }
    allfills = {"BOOK": actual, **refs}
    ok = bool(intent and all(x["status"] != "missing" for x in allfills.values()))
    prices = ok and all(x["lots"] for x in allfills.values())
    result = dict(
        refs=refs,
        quantity_valid=ok,
        cost_valid=bool(prices),
        intent_qty=intent * info["step"],
    )
    if ok:
        rates = {m: x["lots"] / intent for m, x in allfills.items()}
        result.update(
            rates=rates, volume_error={m: abs(rates[m] - rates["BOOK"]) for m in refs}
        )
        result["contrast"] = refs["MINUTE"]["lots"] != refs["FLOW"]["lots"]
        total, _ = volume(obs["bars"][1])
        signed, _ = volume(obs["bars"][1], side)
        result["participation"] = actual["qty"] / total if total else None
        result["side_participation"] = actual["qty"] / signed if signed else None
    if prices:
        center = actual["midpoint"]
        result["usd_weight"] = min(x["qty"] for x in allfills.values()) * center
        costs = {
            m: (side * (x["price"] - center) + x["paid"] / x["qty"]) / center / BP
            for m, x in allfills.items()
        }
        require(abs(costs["BOOK"] - actual["quote_cost_bp"]) < 1.0e-7, "price identity")
        result.update(
            cost_bp=costs,
            cost_error_bp={m: abs(costs[m] - costs["BOOK"]) for m in refs},
        )
    return result
