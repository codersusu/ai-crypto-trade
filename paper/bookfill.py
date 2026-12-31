"""Independent per-account paper execution. Use observations at the scheduled instants, never later prints.

A window is replayed in chronological order after closing. Its immutable inputs
are the original intent, starting inventory/cash, and the arrival and delayed
books. Cash changes from later funding corrections are not available here.
"""

from math import ceil, copysign, floor, fsum, isfinite, ulp

from . import BOOKS
from .ledger import Incomplete, trade, value

F = "F_base"
START = 1798761600  # 2027-01-01 00:00 UTC. Keep the existing run and its opening day.
MODEL = "depth-v1"
SHORT_ONE = 0.07
SHORT_TOTAL = 0.25
FEE = 0.0005
OPEN_LIMIT = 0.002
DEPTH_AT = (240, 960, 1860, 2760)
DELAY_MS = 500
FRESH_MS = 2500


def allocation(day, targets):
    """Only clip F short weights. Keep the research signal and CF untouched."""
    if day < START:
        return dict(targets=targets)
    raw = targets[F]
    capped = {k: max(-SHORT_ONE, w) for k, w in raw.items()}
    total = -fsum(min(w, 0) for w in capped.values())
    factor = SHORT_TOTAL / max(SHORT_TOTAL, total)
    effective = {k: (v * factor if v < 0 else v) for k, v in capped.items()}
    return dict(targets={**targets, F: effective}, f_raw=raw, f_model=MODEL, depth_model=MODEL)


def tag_order(o):
    """Lock the execution rule and retain odd-lot dust after a step-size change."""
    o.update(model=MODEL, fee_rate=FEE)
    if o["side"] == "cut" and not o["reason"]:
        q, step = abs(o["delta"]), o["step"]
        lots = floor(q / step + 1e-8)
        allowed = min(q, lots * step)
        if not lots or allowed + 1e-12 < o["min_qty"]:
            o.update(reason="lot", delta=0.0)
        else:
            o["delta"] = copysign(allowed, o["delta"])


def split(order):
    """Allocate whole lots using only the intent. Preserve all requested units."""
    if order["reason"] or not order["delta"]:
        return {}
    step = order["step"]
    lots = round(abs(order["delta"]) / step)
    minimum = max(1, ceil(order["min_qty"] / step - 1e-8))
    if order["side"] == "add":
        minimum = max(minimum, ceil(order["threshold"] / order["ref"] / step - 1e-8))
    count = max(1, min(4, lots // minimum))
    slots = {1: (0,), 2: (0, 2), 3: (0, 1, 3), 4: (0, 1, 2, 3)}[count]
    return {slot: (lots // count + int(i < lots % count)) * step for i, slot in enumerate(slots)}


def _valid(snapshot):
    t = snapshot["observed"]
    if not (-250 <= t - snapshot["exchange"] <= FRESH_MS and 0 <= t - snapshot["received"] <= FRESH_MS):
        return False
    for side, sign in (("asks", 1), ("bids", -1)):
        rows = snapshot[side]
        if not 1 <= len(rows) <= 10:
            return False
        if not all(isfinite(p) and p > 0 and isfinite(q) and q > 0 for p, q in rows):
            return False
        if any(sign * (b[0] - a[0]) <= 0 for a, b in zip(rows, rows[1:])):
            return False
    return snapshot["asks"][0][0] > snapshot["bids"][0][0]


def _quote(evidence, at):
    """Match the exact child window and a continuous order book on both sides."""
    try:
        a, b = evidence["arrival"], evidence["active"]
        if not a or not b or not _valid(a) or not _valid(b):
            return None
        if not (
            0 <= a["observed"] - at <= 1000
            and DELAY_MS <= b["observed"] - a["observed"] <= DELAY_MS + 500
            and a["anchor"] == b["anchor"]
            and a["gaps"] == b["gaps"]
            and b["seq"] >= a["seq"] >= a["anchor"]
        ):
            return None
        return a, b
    except (KeyError, TypeError, IndexError, ValueError, OverflowError):
        return None


def _limits(batch, balance, books, marks, at, name=F):
    """Reserve this slot together before any delayed execution is known.

    A gap in one prospective instrument cannot release capacity after the
    decision. A missing mark on inventory blocks new risk, never an exit.
    """
    if not batch or batch[0][0]["side"] == "cut":
        return {o["symbol"]: (qty, qty) for o, qty in batch}

    def mark(k):
        row = marks["values"][k]
        px = row["price"]
        if not (-3 <= marks["at"] / 1000 - row["ts"] <= 30 and isfinite(px) and px > 0):
            raise ValueError("unusable mark")
        return px

    try:
        if not 0 <= marks["at"] - at <= 1000:
            return {}
        prices = {k: mark(k) for k in balance["qty"]}
        nav, gross = value(balance, prices)
    except (KeyError, ValueError, TypeError, OverflowError):
        return {}

    candidates = {}
    reserve = []
    for o, qty in batch:
        k = o["symbol"]
        try:
            a = books[k]["arrival"]
            if not _valid(a) or a["observed"] != marks["at"]:
                continue
            mid = (a["bids"][0][0] + a["asks"][0][0]) / 2
            px = mark(k)
        except (KeyError, ValueError, TypeError, IndexError, OverflowError):
            continue
        sign = 1 if o["delta"] > 0 else -1
        worst = mid * (1 + sign * OPEN_LIMIT) * (1 + sign * FEE)
        reserve.append(qty * max(0, sign * (worst - px)))
        candidates[k] = (qty, max(px, mid), sign, o["step"])

    # Use one conservative post-cost equity estimate for all simultaneous
    # children. A symbol's alphabetical rank must never allocate risk budget.
    equity = max(0.0, nav - fsum(reserve))
    amounts = {k: qty * px for k, (qty, px, _, _) in candidates.items()}
    if name == F:
        shorts = {k: -q * prices[k] for k, q in balance["qty"].items() if q < 0}
        room = max(0.0, SHORT_TOTAL * equity - fsum(shorts.values()))
        if max(shorts.values(), default=0.0) > SHORT_ONE * nav + 1e-8:
            room = 0.0
        adding = [k for k in candidates if candidates[k][2] < 0]
        for k in adding:
            limit = max(0.0, SHORT_ONE * equity - shorts.get(k, 0.0))
            amounts[k] = min(amounts[k], limit)
        factor = min(1.0, room / max(1e-9, fsum(amounts[k] for k in adding)))
        for k in adding:
            amounts[k] *= factor
    # Match the per-account gross ceiling and prudential reserve in ledger.orders.
    leverage = BOOKS[name][2]
    available = max(0.0, equity - gross / leverage)
    scale = min(1.0, available / max(1e-9, fsum(amounts.values())) / (1 / leverage + 0.0246))
    return {
        k: (
            min(qty, floor(amounts[k] / px / step + 1e-8) * step) if name == F and sign < 0 else qty,
            min(qty, floor(amounts[k] * scale / px / step + 1e-8) * step),
        )
        for k, (qty, px, sign, step) in candidates.items()
    }


def _child(o, qty, limits, evidence, at, slot):
    """No extrapolation beyond the ten visible levels. Never chase a missed child."""
    z = dict(slot=slot, size=qty, qty=0.0, missed={})
    quote = _quote(evidence, at)
    if not quote:
        z["missed"]["book_gap"] = qty
        return z
    a, b = quote
    mid = (a["bids"][0][0] + a["asks"][0][0]) / 2
    z.update(arrival=a["observed"], observed=b["observed"], mid=mid)
    sign = 1 if o["delta"] > 0 else -1
    adding = o["side"] == "add"
    if limits is None:
        z["missed"]["book_gap"] = qty
        return z
    risk_limit, allowed = limits
    if risk_limit < qty:
        z["missed"]["short_limit"] = qty - risk_limit
    if allowed < risk_limit:
        z["missed"]["collateral"] = risk_limit - allowed
    levels = [
        (p, v)
        for p, v in b["asks" if sign > 0 else "bids"]
        if not adding or sign * (p / mid - 1) <= OPEN_LIMIT + 1e-12
    ]
    step = o["step"]
    take = min(allowed, floor(fsum(v for _, v in levels) / step + 1e-8) * step)
    if take < allowed:
        z["missed"]["book_depth"] = allowed - take
    if not take:
        return z
    rest, cost = take, 0.0
    for px, volume in levels:
        q = min(rest, volume)
        cost += px * q
        rest -= q
        if rest <= 0:
            break
    if take + 1e-12 < o["min_qty"] or (adding and min(cost, take * mid) < o["threshold"] - 1e-8):
        z["missed"]["post_min"] = take
        return z
    z.update(qty=take, px=cost / take, slip_cash=sign * (cost - take * mid))
    return z


def _samples(db, kind, t):
    # The DB enforces UNIQUE(run,kind,slot,tag). Ignore other hours and tags.
    return {
        tag: row for ts, tag, row in db.recent(kind, t, t) if ts == t and tag in {"0", "1", "2", "3"}
    }


def replay_all(db, s, t):
    """Read each sample once. Alternative accounts never consume each other's depth."""
    batches = {
        name: rows
        for name, rows in s["pending"].items()
        if name in BOOKS and any(o.get("model") == MODEL and not o["reason"] for o in rows)
    }
    if not batches:
        return {}
    books = _samples(db, "probe_inputs", t)
    # Keep the original kind for in-flight F-only observations.
    marks = _samples(db, "f_marks", t)
    return {name: _replay(name, rows, s, t, books, marks) for name, rows in batches.items()}


def replay_window(db, s, t):
    """F-only view for historical replay."""
    return replay_all(db, s, t).get(F, {})


def _replay(name, batch, s, t, books, marks):
    """Use only the inventory and cash visible when intents were committed."""
    w = s["work"]
    cash = w.get("depth_cash", {}).get(name)
    if cash is None and name == F:
        cash = w.get("f_cash")
    if cash is None or not isfinite(cash) or any(o.get("model") != MODEL for o in batch):
        raise Incomplete(f"Missing depth execution context {name}")
    balance = dict(qty=dict(s["books"][name]["qty"]), cash=cash)
    parts = {o["symbol"]: split(o) for o in batch}
    fills = {k: [] for k in parts}
    for j, offset in enumerate(DEPTH_AT):
        at = (t + offset) * 1000
        requests = [(o, parts[o["symbol"]][j]) for o in batch if j in parts[o["symbol"]]]
        observations = books.get(str(j), {})
        limits = _limits(requests, balance, observations, marks.get(str(j)), at, name=name)
        for o, qty in requests:
            k = o["symbol"]
            child = _child(o, qty, limits.get(k), observations.get(k), at, j)
            fills[k].append(child)
            if child["qty"]:
                units = child["qty"] * (1 if o["delta"] > 0 else -1)
                balance["qty"][k] = balance["qty"].get(k, 0.0) + units
                balance["cash"] -= (units + abs(units) * FEE) * child["px"]
    return fills


def settle_book(b, o, children, ts, spent):
    """Aggregate without changing the historical journal or its replay semantics."""
    k = o["symbol"]
    if o["reason"]:
        return None, o["reason"]
    losses = {}
    for child in children:
        for reason, q in child["missed"].items():
            losses[reason] = losses.get(reason, 0.0) + q
    qty = fsum(x["qty"] for x in children)
    expected = abs(o["delta"])
    if b["qty"].get(k, 0.0) != o["before"] or abs(qty + fsum(losses.values()) - expected) > max(
        o["step"] * 1e-5, 4 * ulp(expected)
    ):
        raise Incomplete("Unbalanced depth order")
    reason = max(losses, key=losses.get) if losses else "filled"
    if not qty:
        return None, reason
    px = fsum(x["qty"] * x.get("px", 0.0) for x in children) / qty
    event = trade(
        b, k, qty if o["delta"] > 0 else -qty, px, qty * px * FEE, o["step"], o["listing"], ts, o["side"]
    )
    spent[k] = spent.get(k, 0.0) + qty * o["ref"]
    if not losses and abs(expected - abs(o["diff"])) > o["step"] * 1e-6:
        if o["scale"] < 1:
            reason = "collateral"
        elif o["budget"] + 1e-8 < abs(o["diff"] * o["ref"]):
            reason = "capacity"
        else:
            reason = "rounded"
    return event, reason
