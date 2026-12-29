"""Spot grid with separate active inventory, terminal holdings and gains.

Adaptation of arXiv:2506.11921, not the authors' programs. Time indices
are UTC minutes from 2021-01-01. No position shorts or cash injections.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import math
import numpy as np
import pandas as pd

from carry_market import offset
from spot import save
from spot_fees import fee
from spot_markets import MINUTES, SYMBOLS, prices

WINGS = 6
PERIODS = {
    "paper": (0, offset("2024-08-01")),
    "later": (offset("2024-08-01"), MINUTES),
    "published": (offset("2025-07-01"), MINUTES),
    "whole": (0, MINUTES),
}
CASES = ("standard", "paper_fee", "zero", "through")
RULES = {"DGT": 1.05, "DGT_FAST": 1.005, "HOLD50": 0.0, "HOLD100": 0.0}


def unit(symbol):
    return 0.00001 if symbol == "BTCUSDT" else 0.0001


def commission(symbol, k, case):
    if case == "zero":
        return 0.0
    if case == "paper_fee":
        return 0.0008
    return fee(symbol, k)


def adverse(case):
    return 0.0 if case == "zero" else 0.0001


@dataclass
class Wallet:
    step: float
    cash: float = 1000.0
    retained: float = 0.0
    active: int = 0
    reserve: int = 0
    stack: list = field(default_factory=list)
    events: list = field(default_factory=list)

    @property
    def available(self):
        return self.cash - self.retained

    def reset(self, at_bottom):
        if at_bottom:
            self.reserve += self.active
            self.active = 0
        else:
            assert self.active == 0
        self.retained = 0.0

    def fill(self, k, q, raw, px, c, action, level, initial=False, final=False):
        assert q and px > 0 and raw > 0
        assert not self.events or self.events[-1]["minute"] < k
        cost = abs(q) * self.step * px * c
        slippage = (px - raw) * q * self.step
        delta = -q * self.step * px - cost
        self.cash += delta
        pnl = short_pnl = short_sales = aged = 0.0
        if q > 0:
            self.stack.append([k, q, px * (1 + c)])
            self.active += q
        else:
            needs = -q
            if final:
                frozen = max(0, needs - self.active)
                self.reserve -= frozen
                self.active -= needs - frozen
            else:
                self.active -= needs
            while needs:
                i, z, basis = self.stack[-1]
                use = min(z, needs)
                profit = use * self.step * (px * (1 - c) - basis)
                pnl += profit
                if k - i <= 240:
                    short_pnl += profit
                    short_sales += use * self.step * px
                aged += (k - i) * use
                needs -= use
                if use == z:
                    self.stack.pop()
                else:
                    self.stack[-1][1] -= use
            if not final:
                self.retained += max(0, pnl)
        assert self.available >= -1e-7 and self.active >= 0 and self.reserve >= 0
        self.events.append(
            dict(
                minute=k,
                action=action,
                level=level,
                units=q,
                raw=raw,
                price=px,
                paid=cost,
                impact=slippage,
                delta=delta,
                cash=self.cash,
                retained=self.retained,
                active=self.active,
                reserve=self.reserve,
                pnl=pnl,
                within4=short_pnl,
                sales4=short_sales,
                age_units=aged,
                start=int(initial),
                terminal=int(final),
            )
        )


def permitted(x, k, q, px, step):
    return x[k, 5] * 0.01 >= abs(q) * step * px and x[k, 4] > 0


def crossing(x, start, end, step, orders, strict):
    """First qualifying minute. One historical print is not an order fill.
    Require strict trade-through with a volume check, or a full bar past.
    Fixed buy precedence on ambiguous paths. No best-path choice.
    """
    for left in range(start, end, 4096):
        right = min(end, left + 4096)
        window = x[left:right]
        hits = []
        for q, p in orders:
            if q > 0:
                through = window[:, 1 if strict else 2] < p
            else:
                through = window[:, 2 if strict else 1] > p
            ok = (
                through
                & (window[:, 5] * 0.01 >= abs(q) * step * p)
                & (window[:, 4] > 0)
            )
            if ok.any():
                hits.append((left + int(np.argmax(ok)), int(q < 0), q, p))
        if hits:
            hits.sort()
            k, _, q, p = hits[0]
            ambiguous = int(len(hits) > 1 and k == hits[1][0])
            return k, q, p, ambiguous
    return None


def initialize(wallet, x, prev, stop, symbol, case, frac):
    step = wallet.step
    ref = x[prev, 3]
    assert x[prev, 4] > 0 and ref > 0
    budget = wallet.available * frac
    want = int(
        budget
        / (step * ref * (1 + adverse(case)) * (1 + commission(symbol, prev, case)))
    )
    if want * step * ref < 10:
        return None
    for k in range(prev + 2, stop):
        if not x[k, 4] > 0:
            continue
        p = x[k, 0]
        px = p * (1 + adverse(case))
        c = commission(symbol, k, case)
        q = min(want, int(wallet.available / (step * px * (1 + c))))
        if q * step * px < 10:
            return None
        if permitted(x, k, q, px, step):
            wallet.fill(k, q, p, px, c, "init", 0, initial=True)
            return k
    return None


def pair(wallet, center, level, factor, worst_fee):
    lo = math.floor(100 * center * factor ** (level - 1) + 1e-7) * 0.01
    hi = math.ceil(100 * center * factor ** (level + 1) - 1e-7) * 0.01
    buy = int(wallet.available / ((WINGS + level) * (1 + worst_fee) * wallet.step * lo))
    sell = wallet.active // (WINGS - level)
    if min(buy * wallet.step * lo, sell * wallet.step * hi) < 10:
        return ()
    return ((buy, lo), (-sell, hi))


def aggressive(w, x, k, stop, q, symbol, case):
    sign = 1 if q > 0 else -1
    step = w.step
    for j in range(k, stop):
        if not x[j, 4] > 0:
            continue
        p = x[j, 0]
        px = p * (1 + sign * adverse(case))
        z = (
            min(q, int(w.available / (step * px * (1 + commission(symbol, j, case)))))
            if q > 0
            else q
        )
        if abs(z) * step * px < 10:
            return None
        if permitted(x, j, z, px, step):
            return j, z, p, px
    return None


def liquidate(w, x, start, stop, symbol, case):
    for j in range(start, stop):
        if not (w.active + w.reserve) or not x[j, 4] > 0:
            continue
        px = x[j, 0] * (1 - adverse(case))
        available = w.active + w.reserve
        q = min(available, int(0.01 * x[j, 5] / (px * w.step)))
        if available * w.step * px < 10 or q == 0:
            continue
        w.fill(
            j, -q, x[j, 0], px, commission(symbol, j, case), "liquidate", 0, final=True
        )
    total = w.active + w.reserve
    if total:
        assert total * w.step * x[stop - 1, 3] < 10, "illiquid terminal sale"
    return total


def program(sym, x, rule, case, start, end):
    factor = RULES[rule]
    step = unit(sym)
    w = Wallet(step)
    last = end - 60
    prev = start
    while prev < last and not x[prev, 4] > 0:
        prev += 1
    if prev >= last:
        raise ValueError("no prior bar")
    tops = bottoms = two = halt = 0
    while prev + 2 < last:
        c = commission(sym, prev, case)
        if factor and w.available < 2 * WINGS * 10 * (1 + c):
            halt = prev
            break
        k = initialize(w, x, prev, last, sym, case, 1 if rule == "HOLD100" else 0.5)
        if k is None:
            halt = prev
            break
        if not factor:
            break
        center = x[k, 0]
        level = 0
        while k + 2 < last and abs(level) < WINGS:
            # Reserve enough for the standard commission even if a resting
            # order spans the end of the zero-fee window.
            c = 0.001 if case in ("standard", "through") else commission(sym, k, case)
            orders = pair(w, center, level, factor, c)
            if not orders:
                halt = k
                break
            ref = x[k, 3]
            market = [
                q
                for q, limit in orders
                if (q > 0 and ref <= limit) or (q < 0 and ref >= limit)
            ]
            if market:
                nxt = aggressive(w, x, k + 2, last, market[0], sym, case)
                if nxt is None:
                    halt = k
                    break
                j, q, p, px = nxt
                action = "market"
            else:
                hit = crossing(x, k + 2, last, step, orders, case == "through")
                if hit is None:
                    break
                j, q, p, ambiguous = hit
                two += ambiguous
                px = p
                action = "rest"
            level += 1 if q < 0 else -1
            w.fill(j, q, p, px, commission(sym, j, case), action, level)
            k = j
        if abs(level) < WINGS:
            break
        bottoms += int(level < 0)
        tops += int(level > 0)
        w.reset(level < 0)
        prev = k
    dust = liquidate(w, x, last, end, sym, case)
    meta = dict(
        tops=tops,
        bottoms=bottoms,
        ambiguous=two,
        halted=int(halt > 0),
        idle=max(0, end - halt) if halt else 0,
        dust=dust,
    )
    return w, meta


def valuation(w, x, start, end, close, low):
    n = end - start
    assert n % 1440 == 0
    e = w.events
    assert e
    step = w.step
    traded = np.array([v["minute"] - start for v in e], dtype=int)
    assert (np.diff(traded) > 0).all() and traded[0] >= 0 and traded[-1] < n
    # Use the book-keeping events only. Compute exposure and value anew.
    units = np.zeros(n)
    cash = np.zeros(n)
    units[traded] = [v["units"] for v in e]
    cash[traded] = [v["delta"] for v in e]
    cash = cash.cumsum() + 1000
    units = units.cumsum()
    assert units.min() >= 0 and cash.min() >= -1e-7
    assert np.allclose(cash[traded], [v["cash"] for v in e], atol=1e-6, rtol=0.0)
    assert np.array_equal(units[traded], [v["active"] + v["reserve"] for v in e])
    nav = cash + step * units * close[start:end]
    # Dust is written off and is not assumed to be cash.
    nav[-1] = cash[-1]
    assert np.isfinite(nav).all() and nav.min() > 0
    assert abs(nav[-1] - w.cash) < 1e-6
    value = nav[-1]
    prev = np.maximum.accumulate(np.r_[1000.0, nav])[:-1]
    dd = float((1.0 - nav / prev).max())
    stress = float((1.0 - (cash + units * step * low[start:end]) / prev).max())
    # When a resting sell and the low occur in the same bar, the low
    # could come first. Include both paths in the stress calculation.
    rest = traded[np.array([v["action"] == "rest" for v in e])]
    if len(rest):
        pre = cash[rest - 1] + units[rest - 1] * step * low[start + rest]
        stress = max(stress, float((1.0 - pre / prev[rest]).max()))
    marked = units * step * close[start:end]
    held = units > 0
    # A reset at the lower end locks the full ending inventory.
    freeze = next((v["minute"] for v in e if v["level"] == -WINGS), end)
    final = next((v["minute"] for v in e if v["terminal"]), end)
    sales = sum(-v["units"] for v in e if v["units"] < 0)
    basis = sum(q * step * px for _, q, px in w.stack)

    def total(key):
        return sum(v[key] for v in e)

    assert abs(1000.0 + total("pnl") - basis - value) < 1e-6
    assert (
        abs(
            value
            - 1000
            + total("paid")
            + total("impact")
            + sum(v["units"] * v["raw"] * step for v in e)
        )
        < 1e-6
    )
    return dict(
        days=n // 1440,
        fills=len(e),
        starts=total("start"),
        passive=sum(v["action"] == "rest" for v in e),
        market=sum(v["action"] == "market" for v in e),
        ending=total("terminal"),
        cash=value,
        cagr=math.expm1(math.log(value / 1000.0) * 365 * 1440 / n),
        dd=dd,
        stress=max(dd, stress),
        fees=total("paid"),
        impact=total("impact"),
        exposure=np.mean(marked / nav),
        invested=int(held.sum()),
        missing=int(np.count_nonzero(held & ~np.isfinite(x[start:end, 3]))),
        frozen_minutes=max(0, final - freeze),
        within4=total("within4"),
        other=value - 1000 - total("within4"),
        turnover=sum(abs(v["units"]) * v["price"] * step for v in e),
        four_hour_sales=total("sales4"),
        avg_hours=total("age_units") / sales / 60 if sales else None,
        remaining_cost=basis,
    ), nav[1439::1440].copy()


def run():
    totals = []
    daily = []
    events = []
    for symbol in SYMBOLS:
        x = prices(symbol)
        c = pd.Series(x[:, 3]).ffill().to_numpy()
        low = np.where(np.isfinite(x[:, 2]), x[:, 2], c)
        for period, (start, end) in PERIODS.items():
            for case in CASES:
                for rule in RULES:
                    tag = dict(symbol=symbol, period=period, rule=rule, case=case)
                    w, details = program(symbol, x, rule, case, start, end)
                    row, d = valuation(w, x, start, end, c, low)
                    totals.append(dict(**tag, **details, **row))
                    events.extend(dict(**tag, **r) for r in w.events)
                    if case == "standard":
                        daily.extend(
                            dict(**tag, day=start // 1440 + i, nav=v)
                            for i, v in enumerate(d)
                        )
            print(symbol, period, "reconciled", flush=True)
        del x, c, low
    for target, rows in [
        ("accounts.csv", totals),
        ("ledger.csv.gz", events),
        ("daily.csv.gz", daily),
    ]:
        save(rows, "dynamic_" + target)


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    run()
