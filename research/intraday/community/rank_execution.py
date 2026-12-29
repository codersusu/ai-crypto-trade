"""Causal second-by-second execution for the three prespecified liquidity ranks.

Each run starts with cash. Concurrent orders reserve their budgets before looking
at the arrival second. Completed trades enter cash only after the final fill.
A prediction is never filtered by whether a later exit happens to be convenient.
"""

from __future__ import annotations

from collections import Counter
from itertools import groupby
from math import floor
from typing import NamedTuple
import numpy as np
import pandas as pd

from first_cash import SCENES
from first_replay import capacity, exits, settlement
from rank_data import SEC, HOLD, RETRY, N, targets, read

FEEDS = ("aggregate", "raw", "aggressor")
START = 1000.0
ALLOCATION = (0.05, 0.40)
PRICING = {**SCENES, "quote": (5, 1)}
STATUS = (
    "restricted",
    "busy",
    "capped",
    "no_quote",
    "no_grid",
    "too_small",
    "no_print",
    "thin",
    "entered",
)


class Event(NamedTuple):
    event: int
    symbol: str
    day: int
    row: int
    rank: int
    side: int
    entry: int
    step: float
    minimum: float
    cap: float
    ref: float
    before: float
    tick: np.ndarray
    retry: np.ndarray
    displayed: bool = False
    trade_entry: bool = False
    trade_retry: np.ndarray | None = None


def tape(x, raw):
    """Expand only requested seconds. Missing archives must be resolved explicitly."""
    grid = {}
    for symbol, files in groupby(targets(x), key=lambda k: k[0]):
        seconds, values = [], []
        for s, d, idx in files:
            z, status = read(s, d, idx, raw=raw)
            if status != "ok":
                raise ValueError(f"{s} {d} {status} raw={raw}")
            seconds.append(idx + d * SEC)
            values.append(z)
        time, book = np.concatenate(seconds), np.concatenate(values)
        assert np.all(np.diff(time) > 0) and len(book) == len(time)
        assert (book >= 0).all() and np.isfinite(book).all()
        grid[symbol] = time, book
    return grid


def cell(a, row, day, minute):
    """Find a specific historical identity even over UTC rollovers."""
    d, m = divmod(int(minute), 1440)
    j = row + d - day
    if not (
        0 <= j < len(a.info) and a.info[j, 0] == d and a.info[j, 1] == a.info[row, 1]
    ):
        raise ValueError(("identity break", row, day, minute))
    return j, m


def prior_minute(t):
    return (t - 2) // 60 - 1


def schedule(a, x, grid, feed, lag):
    assert feed in FEEDS
    result = []
    for r in x.itertuples(index=False):
        entry = int(r.anchor + lag)
        if r.anchor >= N * SEC - 5 * 3600:
            continue
        row, side = int(r.row), int(r.signed)
        assert side in (-1, 1)
        j, m = cell(a, row, int(r.day), prior_minute(entry))
        _, _, ref, before = a.tape[j, m]
        time, book = grid[r.symbol]
        i, k = time.searchsorted([entry, entry + HOLD])
        assert time[i] == entry and time[k] == entry + HOLD
        assert time[k + RETRY - 1] == entry + HOLD + RETRY - 1
        tick, retry = book[i], book[k : k + RETRY]
        if feed != "aggregate":
            buy, sell = (
                ((1, 2) if side > 0 else (2, 1)) if feed == "aggressor" else (0, 0)
            )
            tick = tick[buy]
            retry = retry[:, sell, :]
        step, minimum, cap = a.rules[row]
        result.append(
            Event(
                int(r.event),
                r.symbol,
                int(r.day),
                row,
                int(r.rank),
                side,
                entry,
                step,
                minimum,
                cap,
                ref,
                before,
                tick,
                retry,
            )
        )
    assert all(
        (u.entry, u.rank) < (v.entry, v.rank) for u, v in zip(result, result[1:])
    )
    return result


def decide(e, budget):
    """Quantity in complete lots, using no arrival prices."""
    if not (e.ref > 0 and e.before > 0):
        return 0, "no_quote"
    if not (e.step > 0 and e.cap > 0):
        return 0, "no_grid"
    qty = min(budget / e.ref, e.cap, 0.001 * e.before)
    request = floor(qty / e.step + 1e-10)
    if request < 1 or request * e.step * e.ref + 1e-9 < e.minimum:
        return 0, "too_small"
    return request, ""


def fallback(a, e, due, remaining, total, out, worse, fills):
    """Stress value for an unresolved residue, never an assumed successful IOC."""
    stop = min(int(a.hours[e.row, 1]), N * 1440)
    start = (due + RETRY + 59) // 60
    for tm in range(start, stop):
        row, m = cell(a, e.row, e.day, tm)
        first, avg, _, qty = a.tape[row, m]
        if not (first > 0 and avg > 0 and qty > 0):
            continue
        price = min(first, avg) if e.side > 0 else max(first, avg)
        price *= 1 - e.side * 0.0012
        residual = price * remaining / total
        fills.append((tm * 60 + 59 - due, remaining))
        return out + residual, worse + residual
    raise ValueError(("cannot value residual", e.event, e.symbol, remaining))


def carry_parts(a, e, units, due, fills):
    """Settlement cash, adverse funding, and carry accrued before midnight."""
    v, events, proxies = settlement(a, e.row, e.day, e.entry, due, units, fills)
    assert np.isfinite(v)
    end = due + fills[-1][0]
    midnight = (e.day + 1) * SEC
    charge = earned = before = 0.0
    count = 0
    for h in range(e.entry // 3600, end // 3600 + 1):
        j, m = cell(a, e.row, e.day, h * 60)
        rate, offset = a.fund[j, m // 60]
        if not np.isfinite(rate):
            continue
        t = h * 3600 + int(offset // 1000)
        if not e.entry < t <= end:
            continue
        left = units - sum(n for lag, n in fills if due + lag < t)
        mark = a.direct[j, m // 60] if a.direct is not None else np.nan
        if not (mark > 0):
            mark = a.mark[j, m // 5, 0]
        assert mark > 0 and left > 0
        amount = -e.side * mark * rate * e.step * left
        if t < midnight:
            before += amount
        charge += min(0.0, amount)
        earned += max(0.0, amount)
        count += 1
    assert abs(e.side * v * units * e.step - charge - earned) < 1e-7
    assert events == count
    return charge, earned, before, events, proxies


def displayed_exit(retry, units, step, trade_retry=None):
    """Use only the current level or increases while its price is unchanged."""
    last_price = last_qty = 0.0
    left, value, fills = units, 0.0, []
    for j, (px, _, _, qty) in enumerate(retry):
        if not px > 0:
            continue
        if trade_retry is not None and trade_retry[j]:
            extra = (
                qty  # Separate trades in successive seconds are not a resting quote.
            )
        else:
            extra = max(0.0, qty - last_qty) if px == last_price else qty
            last_price, last_qty = px, qty
        n = min(left, floor(extra / step + 1e-10))
        if n > 0:
            left -= n
            value += n * px
            fills.append((j, n))
        if not left:
            break
    return left, value / units, value / units, fills


def fill(a, e, requested, budget, nav, scene):
    """Enter once, then retry exits without ever dropping a residual position."""
    fee, slip = PRICING[scene]
    if e.tick[0] <= 0:
        return None, "no_print"
    size = (
        floor(e.tick[3] / e.step + 1e-10) if e.displayed else capacity(e.tick, e.step)
    )
    units = min(requested, size)
    if not units:
        return None, "thin"
    side, due = e.side, e.entry + HOLD
    if e.displayed:
        pending, out, bad_out, fills = displayed_exit(
            e.retry, units, e.step, e.trade_retry
        )
    else:
        pending, out, bad_out, fills = exits(units, e.step, side, e.retry)
    if pending:
        out, bad_out = fallback(a, e, due, pending, units, out, bad_out, fills)
    assert sum(n for lag, n in fills) == units
    done = due + fills[-1][0]
    assert done // 60 < a.hours[e.row, 1], ("exchange settlement", e.event)
    loss, receipts, accrued, events, proxies = carry_parts(a, e, units, due, fills)
    px = e.tick[0]
    extreme = e.tick[1 if side == 1 else 2]
    base = extreme if scene == "adverse" else px
    close = bad_out if scene == "adverse" else out
    opening = base * (1 + side * slip / 10000)
    closing = close * (1 - side * slip / 10000)
    trade_weight = 0.0
    if e.trade_entry or e.trade_retry is not None:
        assert e.displayed and scene == "quote"
        if e.trade_entry:
            opening = base * (1 + side * 0.0003)
        if e.trade_retry is not None:
            trade_weight = (
                sum(
                    n * e.retry[j, 0]
                    for j, n in fills
                    if j < RETRY and e.trade_retry[j]
                )
                / units
            )
            closing -= side * 0.0002 * trade_weight
    qty = units * e.step
    commission = opening * qty * fee / 10000
    fees = commission + closing * qty * fee / 10000
    gross = side * qty * (out - px)
    price = side * qty * (closing - opening)
    funding = loss + receipts
    pnl = price - fees + funding
    assert gross + 1e-7 >= price and 0 < qty <= e.cap + 1e-7

    midnight = (e.day + 1) * SEC
    overnight = 0.0
    if done >= midnight:
        assert due >= midnight, "cannot mark pre-midnight reductions as open"
        mark = a.mark[e.row, -1, 3]
        assert mark > 0
        overnight = side * qty * (mark - opening) - commission + accrued
    return dict(
        event=e.event,
        symbol=e.symbol,
        rank=e.rank,
        row=e.row,
        day=e.day,
        side=side,
        entry=e.entry,
        done=done,
        prior_nav=nav,
        budget=budget,
        ref=e.ref,
        before=e.before,
        minimum=e.minimum,
        step=e.step,
        requested=requested,
        units=units,
        qty=qty,
        px=px,
        out=out,
        opening=opening,
        closing=closing,
        commission=commission,
        gross=gross,
        impact=gross - price,
        fees=fees,
        charges=loss,
        receipts=receipts,
        funding=funding,
        settlements=events,
        proxies=proxies,
        pnl=pnl,
        exit_fills=len(fills),
        trade_entry=int(e.trade_entry),
        trade_exit_weight=trade_weight,
        residual=pending,
        overnight=overnight,
    ), "entered"


def reserve(a, active, t):
    """Use only previously closed prices and previously matched orders."""
    held, counts, used = set(), Counter(), 0.0
    for p in active:
        assert p["entry"] < t <= p["done"]
        j, m = cell(a, p["row"], p["day"], prior_minute(t))
        ref = a.tape[j, m, 2]
        if not (ref > 0):
            ref = p["opening"]
        used += ref * p["qty"]
        counts[p["side"]] += 1
        held.add(p["symbol"])
    assert len(held) == len(active)
    return held, counts, used


def batch(a, group, active, nav, scene, *, allocation=ALLOCATION):
    """Freeze simultaneous submissions. A same-second exit still occupies a slot."""
    weight, cap = allocation
    assert 0 < weight <= cap <= 1
    held, counts, used = reserve(a, active, group[0].entry)
    attempts, reasons = [], Counter()
    for e in group:
        if e.entry // 60 >= a.hours[e.row, 0]:
            reasons["restricted"] += 1
            continue
        if e.symbol in held:
            reasons["busy"] += 1
            continue
        budget = min(weight * nav, cap * nav - used)
        if counts[e.side] >= 4 or budget < 1e-8:
            reasons["capped"] += 1
            continue
        counts[e.side] += 1
        used += budget
        held.add(e.symbol)
        lots, reason = decide(e, budget)
        if not lots:
            reasons[reason] += 1
        else:
            attempts.append((e, lots, budget))
    new = []
    for e, lots, budget in attempts:
        row, reason = fill(a, e, lots, budget, nav, scene)
        reasons[reason] += 1
        if row is not None:
            new.append(row)
    assert len(group) == sum(reasons.values())
    return new, reasons


def book(a, events, start, end, scene, *, allocation=ALLOCATION):
    """No leverage. Day d sizing uses the marked close of d-1 only."""
    first = start * SEC
    last = end * SEC - 5 * 3600
    events = [e for e in events if first <= e.entry and e.entry - e.entry % 900 < last]
    cash = prev = START
    balance = np.full(end - start, START)
    active, positions, peak, i = [], [], 0, 0
    counts = Counter()
    for d in range(start, end):
        midnight = (d + 1) * SEC
        while i < len(events) and events[i].entry < midnight:
            j, t = i + 1, events[i].entry
            while j < len(events) and events[j].entry == t:
                j += 1
            cash += sum(p["pnl"] for p in active if p["done"] < t)
            active = [p for p in active if p["done"] >= t]
            new, summary = batch(
                a, events[i:j], active, prev, scene, allocation=allocation
            )
            positions.extend(new)
            active.extend(new)
            counts.update(summary)
            peak = max(peak, len(active))
            i = j
        cash += sum(p["pnl"] for p in active if p["done"] < midnight)
        active = [p for p in active if p["done"] >= midnight]
        assert all(p["day"] == d for p in active)
        prev = cash + sum(p["overnight"] for p in active)
        assert prev > 0
        balance[d - start] = prev
    assert not active and i == len(events) == sum(counts.values())
    assert (
        peak <= 8 and counts["entered"] == len(positions) and set(counts) <= set(STATUS)
    )
    assert abs(prev - START - sum(p["pnl"] for p in positions)) < 1e-6
    return pd.DataFrame(positions), balance, {k: counts[k] for k in STATUS}, peak
