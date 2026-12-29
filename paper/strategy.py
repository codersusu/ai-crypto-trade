"""Incremental, calendar-time version of engine/twelve/{rebuild,plan}12.

No execution data, returns after the close or balances enter this module.
A frame has one row per valid listing: (close, quote, taker quote, payment flag,
listing identity, last settled funding hour). Flag: 0 missing, 1 paid, 2 hot.
All timestamps outside the exchange adapter use UTC epoch seconds.
"""

from math import fsum, isfinite, sqrt
from statistics import median

from . import DAY, VERSION


def initial():
    return dict(
        version=VERSION,
        asof=None,
        market={},
        prior=[],
        retained=[],
        batches={k: [] for k in "CEF"},
        recent=[],
    )


def push(seq, item, n):
    seq.append(item)
    if len(seq) > n:
        del seq[0]


def update_market(state, day, rows):
    if (
        state["version"] != VERSION
        or (state["asof"] is not None and day != state["asof"] + DAY)
        or day % DAY
    ):
        raise ValueError("Nonconsecutive market calendar")
    active = {}
    adv = {}
    for symbol, row in rows.items():
        close, quote, buyer, paid, listing, last = row
        if not (
            isfinite(close)
            and close > 0
            and isfinite(quote)
            and quote >= 0
            and isfinite(buyer)
            and 0 <= buyer <= quote
            and paid in (0, 1, 2)
        ):
            raise ValueError(f"Bad daily row {symbol}")
        a = state["market"].get(symbol)
        if a is None or a["id"] != listing:
            a = dict(id=listing, n=0, c=[], q=[], f=[], p=[])
        a["n"] += 1
        a["last"] = last
        push(a["c"], close, 46)
        push(a["q"], quote, 30)
        push(a["f"], (2 * buyer - quote) / quote if quote > 0 else None, 14)
        push(a["p"], paid, 7)
        active[symbol] = a
        if len(a["q"]) >= 15:
            adv[symbol] = min(quote, median(a["q"]))
    state["market"] = active
    state["asof"] = day
    return adv


def tranche(top, bottom, vol):
    out = {}
    for side, cap, ids in ((1, 0.22, top), (-1, 0.14, bottom)):
        weights = {k: 1 / max(0.015, vol[k]) for k in ids}
        total = fsum(weights.values())
        for k, w in weights.items():
            out[k] = side * min(cap, 0.4 * w / total)
    return out


def combine(q):
    out = {}
    for positions, _ in q:
        for k, w in positions.items():
            out[k] = out.get(k, 0.0) + w
    return {k: v / 7 for k, v in out.items() if abs(v) > 1e-12}


def core(q, names, flow, vol):
    ids = sorted(names, key=flow.__getitem__)
    n = len(ids)
    rank = {k: (sum((flow[j] < flow[k]) + (flow[j] <= flow[k]) for j in ids) / n - 1) for k in ids}
    pos = tranche(ids[-3:], ids[:3], vol) if n >= 10 else {}
    push(q, [pos, rank], 7)
    weights = {k: min(0.10, v * 5 / 6) for k, v in combine(q).items() if v > 0}
    if n >= 10:
        score = {
            k: round(fsum(r[k] for _, r in q) / 7, 12)
            for k in names
            if k not in weights and all(k in r for _, r in q)
        }
        weights.update({k: -0.05 for k in sorted(score, key=score.get)[:6]})
    return weights


def strength(weights, flow):
    def leg(side):
        keys = [k for k, w in weights.items() if w * side > 0]
        if not keys or any(k not in flow for k in keys):
            return None
        return fsum(weights[k] * flow[k] for k in keys) / fsum(weights[k] for k in keys)

    a, b = leg(1), leg(-1)
    return a - b if a is not None and b is not None else None


def guard(w, strong):
    clipped = {k: max(-0.05, min(0.15, v * (2 if strong else 1))) for k, v in w.items()}
    f = 0.30 / max(0.30, fsum(-v for v in clipped.values() if v < 0))
    return {k: v if v > 0 else v * f for k, v in clipped.items()}


def accounts(c, e, f, strong):
    blend = {k: 0.8 * c.get(k, 0.0) + 0.2 * f.get(k, 0.0) for k in sorted(c.keys() | f.keys())}
    return dict(
        C_base=c,
        E_base=e,
        C_guard=guard(c, strong),
        E_long150={k: 1.5 * v if v > 0 else v for k, v in e.items()},
        F_base=f,
        CF_guard=guard(blend, strong),
    )


def returns(prices):
    return [v / u - 1 for u, v in zip(prices, prices[1:], strict=False)]


def advance(state, day, rows, btc="BTCUSDT"):
    """Consume a single CLOSED day. Preserve exactly the two latest dated signals."""
    adv = update_market(state, day, rows)
    market = state["market"]
    flow = {k: fsum(a["f"]) / 14 for k, a in market.items() if len(a["f"]) == 14 and None not in a["f"]}
    med = {
        k: median(a["q"])
        for k, a in market.items()
        if a["n"] >= 90 and min(a["p"]) > 0 and a["q"][-1] >= 1_250_000 and k in flow
    }
    ranked = sorted((k for k, v in med.items() if v >= 5_000_000), key=lambda k: (-med[k], k))
    bench = market.get(btc, {}).get("c", [])
    x = returns(bench)
    mu = fsum(x) / 45
    x = [v - mu for v in x]
    xx = fsum(v * v for v in x)
    vol, residual = {}, {}
    for k in ranked:
        prices = market[k]["c"]
        r = returns(prices)
        avg = fsum(r[-21:]) / 21
        vol[k] = sqrt(fsum((v - avg) ** 2 for v in r[-21:]) / 20)
        if len(x) == 45 and xx > 0:
            beta = fsum(v * z for v, z in zip(r, x, strict=True)) / xx
            residual[k] = prices[-1] / prices[-31] - 1 - beta * (bench[-1] / bench[-31] - 1)
    groups, raw = {}, {}
    q = state["batches"]
    retained = set(state["retained"])
    hot = {k for k in ranked if 2 in market[k]["p"]}
    for b in "CE":
        tail = sorted(ranked[30:72], key=lambda k: (k not in hot, b == "E" and k not in retained))
        names = ranked[:30] + tail[:6]
        groups[b] = {k: flow[k] for k in names}
        raw[b] = core(q[b], names, flow, vol)
        if b == "E":
            state["retained"] = names
    outside = [k for k in ranked[72:] if k in residual]
    groups["F"] = {k: residual[k] for k in outside}
    high = sorted(outside, key=lambda k: -residual[k])[:2]
    low = sorted(outside, key=residual.get)[:2]
    ok = len(outside) >= 10 and residual[high[-1]] > residual[low[-1]]
    push(q["F"], [tranche(high, low, vol) if ok else {}, {}], 7)
    raw["F"] = combine(q["F"])
    s = strength(raw["C"], flow)
    past = [v for v in state["prior"] if v is not None]
    ref = median(past) if len(past) >= 90 else None
    strong = s is not None and ref is not None and s > max(0.0, ref)
    push(state["prior"], s, 365)
    targets = accounts(raw["C"], raw["E"], raw["F"], strong)
    used = set().union(*groups.values(), *targets.values())
    result = dict(
        day=day,
        targets=targets,
        groups=groups,
        strength=s,
        prior=ref,
        strong=strong,
        eligible=len(ranked),
        hot=len(hot),
        adv=adv,
        btc_vol=vol.get(btc),
        closes={k: market[k]["c"][-1] for k in used if k in market},
        listings={k: market[k]["id"] for k in used if k in market},
    )
    push(state["recent"], result, 2)
    return result
