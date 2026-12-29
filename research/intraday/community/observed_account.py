"""Read-only, as-received paper account for a short observation window.

No submission, signing, balances or private venue calls. Assumed route time
is symmetric. Quotes are used only for pricing at the exchange on arrival.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np
from field import data_view
from observed_rules import M, signal_difference


@dataclass(frozen=True)
class Case:
    stream: str = "native"
    transit: int = 100
    minimum: int = 0
    depth: float = 0.5
    slip: float = 0.0


CASES = {
    "standard": Case(),
    "plus_one": Case(slip=1.0),
    "route500": Case(transit=500),
    "wait2": Case(minimum=2000),
    "wait60": Case(minimum=M),
    "wait120": Case(minimum=2 * M),
    "full": Case(depth=1.0),
    "early": Case(stream="early"),
}


class Book:
    def __init__(self, x):
        self.b = data_view(x.sort_values(["T", "u"], kind="stable"))
        self.clock = self.b["t"]

    def take(self, when, requested, step, depth, after=-1):
        j = self.clock.searchsorted(when, "right") - 1
        if j < 0 or j <= after or when - self.clock[j] > 2000:
            return 0, None, j, "no_book"
        if not self.b["askp"][j, 0] > self.b["bidp"][j, 0] > 0:
            return 0, None, j, "invalid"
        hit = "ask" if requested > 0 else "bid"
        prices = self.b[hit + "p"][j]
        sizes = self.b[hit + "q"][j]
        units = paid = 0.0
        for p, q in zip(prices, sizes, strict=True):
            if not (p > 0 and q >= 0):
                break
            part = min(abs(requested) - units, int(q * depth / step + 1e-8))
            units += part
            paid += part * p
            if units >= abs(requested):
                break
        if not units:
            return 0, None, j, "too_thin"
        return (int(units) if requested > 0 else -int(units)), paid / units, j, "ok"


@dataclass
class Prints:
    known: np.ndarray
    clock: np.ndarray
    price: np.ndarray


@dataclass
class Funding:
    stamp: np.ndarray
    amount: np.ndarray


def signal_exit(o, filled, when, prints, indicators, notified, route):
    side = o["side"]
    stop = o["stop"]
    target = o["target"]
    if o["reward"] > 0:
        target = filled + o["reward"] * (filled - stop)
    if o["kind"] == 2:
        stop = filled * 0.96
        target = filled * 1.01
    ack = when + route
    end = when + 240 * M
    reason = "time"
    ready = end
    if (stop > 0 and side * (filled - stop) <= 0) or (
        target > 0 and side * (target - filled) <= 0
    ):
        return ack + route, "beyond", stop, target, ack, ack
    if side > 0:
        k = indicators.searchsorted(when, "right")
        if k < len(indicators) and notified[k] < ready:
            reason = "indicator"
            ready = int(notified[k])
            end = int(indicators[k])
    i, j = prints.known.searchsorted([when, ready])
    p = prints.price[i:j]
    sl = (stop > 0) & (side * (p - stop) <= 1.0e-10)
    tp = (target > 0) & (side * (p - target) >= -1.0e-10)
    reached = ((sl | tp) & (prints.clock[i:j] > when)).nonzero()[0]
    if len(reached):
        k = reached[0]
        ready = int(prints.known[i + k])
        end = int(prints.clock[i + k])
        reason = "stop" if sl[k] else "target"
    assert ready >= end and ready >= when
    return max(ready, ack) + route, reason, stop, target, end, ready


def execute(target, lots, step, raw, case, why, index, stamp):
    q = lots * step
    p = raw * (1 + math.copysign(case.slip / 1.0e4, q))
    turnover = abs(q) * p
    return dict(
        trade=index,
        time=target,
        quote_time=stamp,
        units=lots,
        price=raw,
        paid=p,
        why=why,
        turnover=turnover,
        execution=q * (p - raw),
        fee=turnover * 0.0005,
        raw=-q * raw,
    )


def reconcile(ticket, fills, step, fund):
    t = np.array([x["time"] for x in fills])
    qty = np.array([x["units"] for x in fills])
    raw = np.array([x["price"] for x in fills])
    done = np.array([x["paid"] for x in fills])
    pos = np.r_[0, qty.cumsum()]
    assert (
        pos[-1] == 0
        and (np.diff(t) > 0).all()
        and (pos[1:-1] * ticket["side"] > 0).all()
    )
    assert t[0] == ticket["entry"] and t[-1] == ticket["exit"]
    assert t[0] >= ticket["known"] and t[1] >= ticket["requested"]
    before = pos[t.searchsorted(fund.stamp)]
    carry = -step * (before @ fund.amount)
    fee = abs(qty * step * done).sum() * 0.0005
    price = -qty @ raw * step
    pnl = -qty @ done * step + carry - fee
    assert abs(pnl - (ticket["after"] - ticket["before"])) < 1.0e-7
    assert abs(price - ticket["gross"]) < 1.0e-7
    assert abs(carry - ticket["funding"]) < 1.0e-7
    assert abs(fee - ticket["fee"]) < 1.0e-7
    assert all(0 <= x["time"] - x["quote_time"] <= 2000 for x in fills)


def simulate(sig, base, inst, book, prints, fund, case, stop):
    orders, exits, notify = sig
    cash = 1000.0
    facts = signal_difference(orders, base[0])
    facts.update(
        blocked=0,
        under_min=0,
        no_book=0,
        invalid=0,
        too_thin=0,
        partial=0,
        exit_retries=0,
        trades=0,
        incomplete=0,
        status="closed",
        residual=0,
    )
    assert np.all(np.diff(prints.known) >= 0)
    assert np.all(np.diff(fund.stamp) > 0)
    journal = []
    trades = []
    available = 0
    step = inst.step
    for o in orders:
        if o["decision"] < available:
            facts["blocked"] += 1
            continue
        send = max(o["known"], o["decision"] + case.minimum)
        when = send + case.transit
        plan = min(cash * 0.25, o["turn"] * 0.001)
        want = int(min(plan / o["close"], inst.maxqty) / step + 1e-10)
        if (
            want * step < inst.minqty - 1.0e-9
            or want * step * o["close"] < inst.minnotional - 1.0e-9
        ):
            facts["under_min"] += 1
            continue
        sign = o["side"]
        qty, raw, index, state = book.take(when, sign * want, step, case.depth)
        available = when + case.transit
        if not qty:
            facts[state] += 1
            continue
        trade = len(trades)
        if abs(qty) < want:
            facts["partial"] += 1
        fill = execute(when, qty, step, raw, case, "entry", trade, book.clock[index])
        entry = fill["paid"]
        rows = [fill]
        request, why, sl, tp, trigger, received = signal_exit(
            o, entry, when, prints, exits, notify, case.transit
        )
        live = qty
        next_try = request
        carry = 0.0
        prev = when
        retries = 0
        while live and next_try < stop:
            amount, px, j, _ = book.take(next_try, -live, step, case.depth, index)
            if amount:
                rows.append(
                    execute(next_try, amount, step, px, case, why, trade, book.clock[j])
                )
                i, k = fund.stamp.searchsorted([prev, next_try], "right")
                carry -= live * step * fund.amount[i:k].sum()
                prev = next_try
                index = j
                live += amount
            if live:
                retries += 1
                next_try += 1000
        journal.extend(rows)
        facts["exit_retries"] += retries
        if live:
            facts.update(status="unclosed", incomplete=1, residual=live)
            break
        available = next_try + case.transit
        gross = sum(f["raw"] for f in rows)
        fee = sum(f["fee"] for f in rows)
        execution = sum(f["execution"] for f in rows)
        after = cash + gross + carry - fee - execution
        assert after > 0
        item = dict(
            trade=trade,
            decision=o["decision"],
            source=o["source"],
            known=o["known"],
            send=send,
            entry=when,
            side=sign,
            requested=request,
            exit=next_try,
            trigger=trigger,
            received=received,
            reason=why,
            units=qty,
            want=want,
            entry_px=entry,
            stop=sl,
            target=tp,
            before=cash,
            after=after,
            gross=gross,
            funding=carry,
            fee=fee,
            execution=execution,
            elapsed_ms=next_try - when,
            exit_retries=retries,
        )
        reconcile(item, rows, step, fund)
        trades.append(item)
        cash = after
    summary = dict(
        gross=sum(t["gross"] for t in trades),
        funding=sum(t["funding"] for t in trades),
        fee=sum(t["fee"] for t in trades),
        execution=sum(t["execution"] for t in trades),
        wins=sum(t["after"] > t["before"] for t in trades),
        fills=len(journal),
        final=cash if not facts["incomplete"] else np.nan,
        net=cash - 1000 if not facts["incomplete"] else np.nan,
    )
    facts.update(summary, trades=len(trades))
    if not facts["incomplete"]:
        assert sum(
            facts[k]
            for k in (
                "blocked",
                "under_min",
                "no_book",
                "invalid",
                "too_thin",
                "trades",
            )
        ) == len(orders)
        assert (
            abs(
                cash
                - 1000
                - facts["gross"]
                - facts["funding"]
                + facts["fee"]
                + facts["execution"]
            )
            < 1.0e-6
        )
    return facts, trades, journal
