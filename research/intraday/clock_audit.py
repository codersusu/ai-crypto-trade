"""Independent order selection and timing audit on the original signals.

The reference engine visits five-minute bars. This version visits only order,
retry, funding and day-end events and chooses quantities from the public panel.
It does not read the reference ledger until after the replay is complete.
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import heapq
import math

import numpy as np
import pandas as pd

from evaluate import OUT, periods, write_csv
from panel import CLOSE, VOLUME, OPEN, VWAP
from replay import Account, signal
from signals import HORIZONS

LABELS = ["base", "buffered", "strict_fill"]
D = 1440
RATE = 0.0012
FRACTION = 0.001
MINUTES = range(0, D, 60)
COLUMNS = [
    "minute",
    "action",
    "row",
    "signed_qty",
    "execution",
    "cost",
    "flow",
    "request",
]
CHECKS = (
    "nav cash_end receipts payments penalty friction turnover requested submitted "
    "opened closed partial_entry partial_exit noquote no_volume min_reject step_reject "
    "busy capped exit_retry forced funding_fallback long_count short_count "
    "funding_events open_end capacity_cut"
).split()


@dataclass
class Holding:
    row: int
    direction: int
    size: int
    step: float
    mark: float
    due: int

    def signed(self):
        return self.direction * self.size * self.step


def lot(value, step):
    return int(math.floor(value / step + 1e-10)) if value > 0 else 0


def price(bar, direction):
    return max(bar[OPEN], bar[VWAP]) if direction > 0 else min(bar[OPEN], bar[VWAP])


def replay(book, sig, duration, begin, end, mode="base"):
    assert mode in LABELS
    tape = np.asarray(book.tape).reshape(-1, 4)
    mark = np.asarray(book.mark)
    fund = np.asarray(book.fund)[:, :, 0]
    rows = book.ranks
    info = book.info
    rules = book.rules
    hours = getattr(book, "hours", None)
    actions = []
    daily = []
    cash = 1000.0
    positions = {}
    lag = 1 if mode == "base" else 2
    alive = np.flatnonzero(sig.any(axis=1))
    deadlines = {}
    if hours is not None:
        for tm in np.unique(hours[:, 1]):
            if tm < len(rows) * D:
                deadlines.setdefault(int(tm // D), []).append(int(tm % D))
    clocks = {}
    for slot in alive[(alive >= begin * 96) & (alive < end * 96)]:
        when = int(slot * 15 + 2)
        if when < end * D - 255:
            clocks.setdefault(when // D, []).append(when % D)

    def equity():
        x = cash
        for p in positions.values():
            x += p.signed() * p.mark
        return x

    def remove(tm, p):
        nonlocal cash
        dq = -p.signed()
        cost = abs(dq) * p.mark * 0.05
        cash -= dq * p.mark + cost
        stat["penalty"] += cost
        stat["forced"] += 1
        actions.append((tm, 4, p.row, dq, p.mark, cost, 0.0, abs(dq)))

    def fill(t, action, r, dq, px, request):
        nonlocal cash
        amount = abs(dq) * px
        cost = amount * RATE
        cash -= dq * px + cost
        actions.append((t, action, r, dq, px, cost, 0.0, request))
        stat["turnover"] += amount
        stat["friction"] += cost

    def observe(b):
        # Only the last completed five-minute mark can size another order.
        if b < 0:
            return
        for p in positions.values():
            close = mark[p.row, b, 3]
            if not close > 0:
                close = tape[p.row * D + b * 5 + 4, CLOSE]
            if close > 0:
                p.mark = close

    for d in range(begin, end):
        stat = Counter()
        base = d * D
        for identity, p in list(positions.items()):
            r = p.row + 1
            if r < len(info) and info[r, 0] == d and info[r, 1] == identity:
                p.row = r
            else:
                remove(base, p)
                del positions[identity]
        active = clocks.get(d, [])
        # Merge scheduled decisions with settlement instants and live exits.
        pending = set(MINUTES if active or positions else ())
        pending.update(active)
        if hours is not None:
            # Includes half-hour expirations such as the 2022 LUNA suspension.
            for deadline in deadlines.get(d, ()):
                pending.add(deadline)
        for p in positions.values():
            if p.due < base + D:
                pending.add(max(0, p.due - base))
        heap = list(pending)
        heapq.heapify(heap)

        def schedule(u):
            if u < D and u not in pending:
                heapq.heappush(heap, u)
                pending.add(u)

        while heap:
            u = heapq.heappop(heap)
            tm = base + u
            if not positions and u % 15 != 2:
                continue
            observe(u // 5 - 1)
            if hours is not None:
                for identity, p in list(positions.items()):
                    if tm >= hours[p.row, 1]:
                        remove(tm, p)
                        del positions[identity]
            if u % 60 == 0:
                for p in positions.values():
                    rate = fund[p.row, u // 60]
                    if not math.isfinite(rate):
                        continue
                    px = mark[p.row, u // 5, 0]
                    if not px > 0:
                        px = p.mark
                        stat["funding_fallback"] += 1
                    amt = -p.signed() * px * rate
                    cash += amt
                    stat["funding_events"] += 1
                    stat["receipts" if amt > 0 else "payments"] += abs(amt)
                    actions.append((tm, 3, p.row, 0.0, px, 0.0, amt, abs(p.signed())))
            if u % 15 == 2 and tm < end * D - 255:
                s = sig[tm // 15]
                prev = equity()
                counts = Counter(p.direction for p in positions.values())
                room = sum(abs(p.signed()) * p.mark for p in positions.values())
                for k in np.flatnonzero(s):
                    r = int(rows[d, k])
                    identity = int(info[r, 1])
                    side = int(s[k])
                    stat["requested"] += 1
                    if hours is not None and tm >= hours[r, 0]:
                        continue
                    if identity in positions:
                        stat["busy"] += 1
                        continue
                    budget = min(prev * 0.05, prev * 0.40 - room)
                    if counts[side] >= 4 or budget < 1e-8:
                        stat["capped"] += 1
                        continue
                    counts[side] += 1
                    room += budget
                    grid, minimum, ceiling = rules[r]
                    index = r * D + u
                    prep = tape[index - lag]
                    if not (prep[CLOSE] > 0 and prep[VOLUME] > 0):
                        stat["noquote"] += 1
                        continue
                    if not grid > 0:
                        stat["step_reject"] += 1
                        continue
                    size = min(budget / prep[CLOSE], ceiling)
                    cap = FRACTION * prep[VOLUME]
                    if cap < size:
                        stat["capacity_cut"] += 1
                    units = lot(min(size, cap), grid)
                    if not units:
                        stat["step_reject"] += 1
                        continue
                    order = units * grid
                    if order * prep[CLOSE] + 1e-9 < minimum:
                        stat["min_reject"] += 1
                        continue
                    stat["submitted"] += 1
                    bar = tape[index]
                    m = tape[index - 1]
                    if not (bar[VWAP] > 0 and m[CLOSE] > 0 and m[VOLUME] > 0):
                        stat["noquote"] += 1
                        continue
                    got = min(units, lot(min(m[VOLUME], bar[VOLUME]) * FRACTION, grid))
                    if not got:
                        stat["no_volume"] += 1
                        continue
                    px = price(bar, side)
                    small = got * grid * px + 1e-9 < minimum
                    stat["below_after_fill"] += int(small)
                    if small and mode == "strict_fill":
                        # Only an execution stress. Unused budget never backs another order.
                        continue
                    p = Holding(r, side, got, grid, px, tm + duration)
                    positions[identity] = p
                    stat["opened"] += 1
                    stat["partial_entry"] += int(got < units)
                    stat["long_count" if side == 1 else "short_count"] += 1
                    fill(tm, 1, r, p.signed(), px, order)
                    schedule(u + duration)
            for identity, p in list(positions.items()):
                if p.due > tm:
                    continue
                stat["exit_retry"] += int(p.due < tm)
                k = p.row * D + u
                past, now = tape[k - 1 : k + 1]
                if not (now[VWAP] > 0 and past[CLOSE] > 0):
                    stat["noquote"] += 1
                    schedule(u + 1)
                    continue
                got = min(
                    p.size, lot(min(now[VOLUME], past[VOLUME]) * FRACTION, p.step)
                )
                if not got:
                    stat["no_volume"] += 1
                    schedule(u + 1)
                    continue
                dq = -p.direction * got * p.step
                fill(tm, 2, p.row, dq, price(now, -p.direction), abs(p.signed()))
                p.size -= got
                if p.size:
                    stat["partial_exit"] += 1
                    schedule(u + 1)
                else:
                    stat["closed"] += 1
                    del positions[identity]
        observe(287)
        if d == end - 1:
            for p in positions.values():
                remove(base + D - 1, p)
            positions.clear()
        stat.update(dict(nav=equity(), cash_end=cash, open_end=len(positions)))
        daily.append([stat[k] for k in [*CHECKS, "below_after_fill"]])
    return pd.DataFrame(daily, columns=[*CHECKS, "below_after_fill"]), pd.DataFrame(
        actions, columns=COLUMNS
    )


def compare(actual, expected, cols, label):
    assert actual.shape[0] == expected.shape[0], (label, len(actual), len(expected))
    x = actual[cols].to_numpy(dtype=float)
    y = expected[cols].to_numpy(dtype=float)
    if not np.allclose(x, y, rtol=1e-10, atol=2e-7):
        i, j = np.argwhere(~np.isclose(x, y, rtol=1e-10, atol=2e-7))[0]
        raise ValueError((label, i, cols[j], x[i, j], y[i, j]))
    return np.max(np.abs(x - y), initial=0.0)


def execute(book, name):
    s = signal(name)
    result = []
    for period, (start, end) in periods(name).items():
        for label in LABELS:
            a, events = replay(book, s, HORIZONS[name], start, end, label)
            error = {}
            if label == "base":
                expected = pd.read_parquet(OUT / f"daily_{name}.parquet")
                target = expected[expected.period == period]
                orig = pd.read_parquet(OUT / f"ledger_{name}_{period}.parquet")
                error["daily_error"] = compare(
                    a, target, CHECKS, (name, period, "days")
                )
                error["event_error"] = compare(
                    events, orig, COLUMNS, (name, period, "events")
                )
            end_nav = a.nav.iloc[-1]
            peak = np.maximum.accumulate(np.r_[1000.0, a.nav])[1:]
            total = a.sum()
            result.append(
                dict(
                    rule=name,
                    period=period,
                    version=label,
                    days=len(a),
                    entries=total.opened,
                    requested=total.requested,
                    submitted=total.submitted,
                    partial=total.partial_entry,
                    under_minimum=total.below_after_fill,
                    forced=total.forced,
                    retries=total.exit_retry,
                    event_count=len(events),
                    turnover=total.turnover,
                    friction=total.friction,
                    funding=total.receipts - total.payments,
                    final=end_nav,
                    cagr=(end_nav / 1000.0) ** (365 / len(a)) - 1,
                    drawdown=(1 - a.nav / peak).max(),
                    **error,
                )
            )
    log = pd.DataFrame(result)
    log.to_parquet(OUT / f"order_clocks_{name}.parquet", index=False)
    print(name, log[log.period.eq("late")].cagr.round(5).tolist(), flush=True)


def collect():
    x = pd.concat(
        [pd.read_parquet(OUT / f"order_clocks_{k}.parquet") for k in HORIZONS],
        ignore_index=True,
    )
    write_csv(x, "order_clocks")
    print(
        x.groupby("version")[["event_count", "daily_error", "event_error"]].agg(
            {"event_count": "sum", "daily_error": "max", "event_error": "max"}
        )
    )
    print(
        x.pivot(index=["period", "rule"], columns="version", values="cagr")
        .round(5)
        .to_string()
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rules", nargs="+", choices=HORIZONS, default=list(HORIZONS))
    p.add_argument("--collate", action="store_true")
    args = p.parse_args()
    if args.collate:
        collect()
    else:
        market = Account()
        for rule in args.rules:
            execute(market, rule)
