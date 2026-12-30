"""Chronological cash, lots, signed funding and multiple exit attempts.

Signal time and assumed action are separate. A complete-minute capacity is a
backward-looking *reconciliation* model, not an observable market order fill.
"""

from dataclasses import dataclass, replace
from datetime import date
import math
import numpy as np
import pandas as pd
from common import WARM, MAJORS, START, ms
from opportunities import WINDOWS
from funding import settlements
from vision import minute_frame
from disputes import repair

EPOCH = ms(WARM)
MARK_OFFSET = (START - WARM).days * 1440
RATE = 1e-4


def floor_usd(asset, day):
    if day < "2023-11-02":
        return 5.0
    return 20.0 if asset == "ETH" else 100.0 if day < "2026-04-15" else 50.0


def when(i):
    return EPOCH + int(i) * 60000


def lots(size, step):
    return int(math.floor(size / step + 1e-10))


def at(a):
    return float(a) if np.isfinite(a) else np.nan


@dataclass(frozen=True)
class Case:
    budget: float = 0.60
    fee: float = 5.0
    friction: float = 3.0
    delay: int = 1
    exit_delay: int = 1
    # size uses 09:59 close, or a later *completed* close before order
    size: str = "signal"
    capacity: str = "minute"
    enter_wait: int = 0
    pay: bool = True
    fee_on_adjusted: bool = False
    initial: float = 1000.0
    fixed: bool = False
    fractional: bool = False
    mark: str = "api"
    drop_minimum: bool = False


BASE = Case()
CASES = {
    "base": BASE,
    "cost2": replace(BASE, fee=10.0, friction=6.0),
    "wait6": replace(BASE, delay=6, exit_delay=6),
    "joint": replace(BASE, fee=10.0, friction=6.0, delay=6, exit_delay=6),
}


@dataclass(frozen=True)
class Plan:
    date: str
    asset: str
    side: int
    t: int  # decision minute
    duration: int  # scheduled exit = t + duration + exit_delay
    price: float  # known at t
    judgment: int = 0  # dynamic exit decision timestamp
    extend: int = -1


def schedule(row, rule, flag=None, judge_shift=0):
    t = int(row.t)
    judge = 0
    if rule in ("dual", "F", "early"):
        if rule == "early":
            flag = False
        assert flag in [0, 1, True, False]
        duration = 480 if flag else 241
        judge = t + 241 + judge_shift
    else:
        duration = int(rule) * 60
    return Plan(
        str(row.date),
        str(row.asset),
        int(row.side),
        t,
        duration,
        float(row.price),
        judge,
        -1 if not judge else int(flag),
    )


class Market:
    def __init__(self, mode="archive", want_spot=True, want_mark=True):
        self.bars = {}
        self.mark = {}
        self.fund = {}
        self.spot = {}
        for s in MAJORS:
            m = minute_frame(s)
            if s == "ETH":
                m = repair(m, mode)
            self.bars[s] = {c: m[c].to_numpy() for c in m.columns}
            if want_spot:
                x = minute_frame(s, "spot")
                self.spot[s] = {c: x[c].to_numpy() for c in x.columns}
            if want_mark:
                z = minute_frame(s, "mark1")
                self.mark[s] = {c: z[c].to_numpy() for c in z.columns}
            rates = settlements(s)
            self.fund[s] = {
                k: rates[k].to_numpy()
                for k in rates.columns
                if k not in ("asset", "utc")
            }
        self.mode = mode

    def minimum(self, p):
        return floor_usd(p.asset, p.date)

    def step(self, p):
        return 0.001

    def quote(self, asset, minute, side, requested, step, case):
        bar = self.bars[asset]
        o = bar["o"][minute]
        v = bar["v"][minute]
        if not math.isfinite(o) or not math.isfinite(v):
            return 0, 0.0, 0.0, when(minute)
        if case.capacity == "ignore":
            return requested, o, v, when(minute)
        if case.capacity == "previous":
            v = min(v, bar["v"][minute - 1])
        elif case.capacity != "minute":
            raise KeyError(case.capacity)
        return min(requested, lots(v * 0.01, step)), o, v, when(minute)

    def settlement_marks(self, asset, start, end):
        if self.mark:
            return self.mark[asset]["c"][start - MARK_OFFSET : end - MARK_OFFSET]
        return self.bars[asset]["c"][start:end]

    def range(self, asset, start, end, kind="mark"):
        if kind == "mark" and self.mark:
            b = self.mark[asset]
            k = MARK_OFFSET
        else:
            b = self.bars[asset]
            k = 0
        return b["h"][start - k : end - k], b["l"][start - k : end - k]

    def settlements(self, asset, left, right):
        f = self.fund[asset]
        i, j = np.searchsorted(f["ms"], [left, right], side="right")
        return f, range(i, j)


def flow(bar, start, end):
    q = bar["q"][start:end]
    buy = bar["Q"][start:end]
    if len(q) != end - start or np.min(q) <= 0 or not np.isfinite(q.sum() + buy.sum()):
        return np.nan
    return buy.sum() * 2 / q.sum() - 1


def confirmation(market, row, shift=0):
    s = row.asset
    start = int(row.t) + 1 + shift
    a = flow(market.bars[s], start, start + 240)
    b = flow(market.spot[s], start, start + 240)
    return a, b, bool(a * row.side > 0 and b * row.side > 0)


def fill_cost(price, qty, side, c, fee=None):
    cash = price * qty
    slip = cash * c.friction * RATE
    trade = cash + side * slip if c.fee_on_adjusted else cash
    return slip, trade * (c.fee if fee is None else fee) * RATE


def trade(m, p, c=BASE, balance=1000.0, events=None, risk=False):
    """Simulate one flat-to-flat mandate. Funding at (entry,exit] in ms."""
    s = p.asset
    u = p.side
    t = p.t
    b = m.bars[s]
    first = t + c.delay
    target = t + p.duration + c.exit_delay
    assert u in (-1, 1) and first < target and c.delay >= 0
    if p.judgment:
        assert target >= p.judgment
    step = m.step(p) if not c.fractional else 1e-8
    ref = {"signal": p.price, "before": b["c"][first - 1], "open": b["o"][first]}[
        c.size
    ]
    cap = (min(balance, c.initial) if c.fixed else balance) * c.budget
    minimum = m.minimum(p) if not c.drop_minimum else 0
    assert math.isfinite(ref) and ref > 0 and cap > 0
    wish = lots(cap / ref, step)
    base = dict(
        date=p.date,
        asset=s,
        side=u,
        t=t,
        decision_ms=when(t),
        scheduled_in=first,
        scheduled_out=target,
        judge=p.judgment,
        extend=p.extend,
        initial_px=p.price,
        reference=ref,
        before=balance,
        minimum=minimum,
        step=step,
        want=wish,
    )

    def emit(**kw):
        if events is not None:
            events.append(dict(date=p.date, asset=s, t=t, **kw))

    def reject(why):
        emit(action=why, time_ms=when(first), side=u, qty=0.0, px=ref, flow=0.0)
        return dict(**base, status=why, after=balance, net=0.0, lots=0)

    if wish < 1 or wish * step * ref < minimum:
        return reject("minimum")
    for entry in range(first, min(target, first + c.enter_wait + 1)):
        accepted, entry_px, volume, entry_ms = m.quote(s, entry, u, wish, step, c)
        if accepted > 0:
            break
        emit(
            action="no_entry",
            time_ms=entry_ms,
            side=u,
            qty=0.0,
            px=entry_px,
            volume=volume,
            flow=0.0,
        )
    if accepted == 0:
        return reject("no_capacity")
    qty = step * accepted
    notional = qty * entry_px
    if notional < minimum:
        return reject("below_min")
    slip, fee = fill_cost(entry_px, qty, u, c)
    emit(
        action="open",
        time_ms=entry_ms,
        side=u,
        qty=qty,
        px=entry_px,
        volume=volume,
        fee=fee,
        slip=slip,
        flow=-slip - fee,
    )
    init_cost = slip + fee
    gross = paid = received = proxy_err = close_value = 0.0
    count = proxy = parts = 0
    left = accepted
    start_ms = entry_ms
    path = []
    cash = balance - init_cost
    for end in range(target, target + 1440):
        amount, px, vol, exit_ms = m.quote(s, end, -u, left, step, c)
        if amount <= 0:
            emit(
                action="wait",
                time_ms=exit_ms,
                side=-u,
                qty=0.0,
                px=px,
                volume=vol,
                flow=0.0,
            )
            continue
        if c.pay:
            f, ids = m.settlements(s, start_ms, exit_ms)
            for k in ids:
                rate = f["rate"][k]
                mark = f["price" if c.mark == "api" else c.mark][k]
                assert math.isfinite(mark) and mark > 0
                payment = -u * left * step * rate * mark
                paid += max(-payment, 0.0)
                received += max(payment, 0.0)
                count += 1
                proxy += int(f["proxy"][k])
                if f["proxy"][k]:
                    proxy_err += (
                        left
                        * step
                        * abs(rate)
                        * max(
                            abs(f["mark_high"][k] - mark), abs(mark - f["mark_low"][k])
                        )
                    )
                stamp = int(f["ms"][k])
                emit(
                    action="funding",
                    time_ms=stamp,
                    side=u,
                    qty=left * step,
                    px=mark,
                    rate=rate,
                    proxy=int(f["proxy"][k]),
                    flow=payment,
                )
                if risk:
                    path.append((stamp, payment, 0))
                cash += payment
        units = amount * step
        friction, commission = fill_cost(px, units, -u, c)
        realized = u * (px - entry_px) * units
        delta = realized - friction - commission
        emit(
            action="close",
            time_ms=exit_ms,
            side=-u,
            qty=units,
            px=px,
            volume=vol,
            fee=commission,
            slip=friction,
            gross=realized,
            flow=delta,
        )
        gross += realized
        fee += commission
        slip += friction
        close_value += px * units
        left -= amount
        parts += 1
        cash += delta
        if not left:
            break
        if risk:
            path.append((exit_ms, delta, amount * step))
        start_ms = exit_ms
    if left:
        raise ValueError(("unliquidated", s, t, left))
    net = gross - slip - fee + received - paid
    assert abs(balance + net - cash) < 1e-7
    z = dict(
        **base,
        status="filled",
        lots=accepted,
        qty=qty,
        entry=entry,
        end=end,
        entry_ms=entry_ms,
        exit_ms=exit_ms,
        wait_in=entry - first,
        wait_out=end - target,
        parts=parts,
        entry_px=entry_px,
        exit_px=close_value / qty,
        volume=volume,
        notional=notional,
        exposure=notional / balance,
        turnover=notional + close_value,
        gross=gross,
        commission=fee,
        friction=slip,
        paid=paid,
        received=received,
        funding=received - paid,
        settlement_count=count,
        proxy=proxy,
        proxy_bound=proxy_err,
        net=net,
        net_bp=10000 * net / notional,
        after=balance + net,
    )
    if risk:
        z.update(excursion(m, z, path, balance - init_cost, c))
    return z


def excursion(m, z, path, start, c):
    """Conservative order within a minute: favorable quote before adverse.

    Mark equity, not a liquidation model. Also show the trade-price extremes.
    A settlement in a minute can occur on either side of the intraminute low.
    """
    s = z["asset"]
    side = z["side"]
    px = z["entry_px"]
    n = z["end"] - z["entry"]
    qty = z["qty"]
    state = start
    if path:
        qty = np.full(n, qty)
        state = np.full(n, start)
        for stamp, cash, released in path:
            k = max(0, (stamp - when(z["entry"])) // 60000)
            qty[k:] -= released
            state[k:] += cash
    extra = {}
    closes = m.settlement_marks(s, z["entry"], z["end"])
    if not np.isfinite(closes).all():
        raise ValueError(("mark_close_gap", z["date"], s))
    current = state + side * qty * (closes - px)
    for name, value in [
        ("mtm", current - (c.fee + c.friction) * RATE * qty * closes),
        ("mid", current),
    ]:
        path_values = np.r_[z["before"], value, z["after"]]
        extra[name + "_high"] = path_values.max()
        extra[name + "_low"] = path_values.min()
        extra[name + "_dd"] = (
            1 - (path_values / np.maximum.accumulate(path_values)).min()
        )
    for key in ["mark", "print"]:
        high, low = m.range(s, z["entry"], z["end"], key)
        if not np.isfinite(high).all() or not np.isfinite(low).all():
            raise ValueError(("risk_gap", s, z["date"], key))
        favorable, adverse = (high, low) if side == 1 else (low, high)
        best = state + side * qty * (favorable - px)
        worst = state + side * qty * (adverse - px)
        if path:
            for stamp, cash, released in path:
                if released == 0:
                    i = (stamp - when(z["entry"])) // 60000
                    if 0 <= i < n:
                        best[i] += max(-cash, 0.0)
                        worst[i] -= max(cash, 0.0)
        top = np.maximum.accumulate(best)
        hi = max(z["before"], top[-1], z["after"])
        lo = min(z["after"], worst.min(), z["before"])
        dd = max(1 - (worst / top).min(), 1 - z["after"] / hi, 1 - lo / z["before"])
        extra[key + "_high"] = hi
        extra[key + "_low"] = lo
        extra[key + "_dd"] = dd
        if key == "mark":
            extra["min_margin"] = float(np.min(worst / (qty * adverse)))
            extra["min_equity"] = lo / z["before"]
            extra["max_entry_risk"] = float(
                1
                - np.min(
                    (worst - (c.fee + c.friction) * RATE * qty * adverse) / z["before"]
                )
            )
    return extra


def run(m, plans, c=BASE, details=False, risk=False):
    equity = float(c.initial)
    trades = []
    events = [] if details else None
    last = 0
    for p in plans:
        assert when(p.t) >= last, ("overlap", p)
        z = trade(m, p, c, equity, events, risk)
        trades.append(z)
        equity = z["after"]
        last = z.get("exit_ms", when(p.t))
    return pd.DataFrame(trades), pd.DataFrame(events)


def stats(x, span, initial=1000.0):
    a, b = WINDOWS[span] if isinstance(span, str) else span
    days = (date.fromisoformat(b) - date.fromisoformat(a)).days
    t = x[x.status == "filled"] if len(x) else x
    nav = np.r_[initial, t.after.to_numpy()] if len(t) else np.array([initial])
    peak = np.maximum.accumulate(nav)
    out = dict(
        start=a,
        stop=b,
        days=days,
        attempts=len(x),
        trades=len(t),
        rejects=len(x) - len(t),
        net=nav[-1] - initial,
        ret=nav[-1] / initial - 1,
        # A known 28-day cross-venue check is too short to annualize.
        cagr=(nav[-1] / initial) ** (365 / days) - 1 if days >= 90 else np.nan,
        dd=(1 - nav / peak).max(),
        ending=nav[-1],
    )
    if not len(t):
        return out
    out.update(
        win=(t.net > 0).mean(),
        mean_bp=t.net_bp.mean(),
        median_bp=t.net_bp.median(),
        direction=(t.gross > 0).mean(),
        long=(t.side == 1).sum(),
        eth=(t.asset == "ETH").sum(),
        extensions=(t.extend == 1).sum(),
        partial=(t.want != t.lots).sum(),
        avg_size=t.exposure.mean(),
        max_size=t.exposure.max(),
        best=t.net.max(),
        worst=t.net.min(),
        avg_hold=(t.end - t.entry).mean(),
        pf=t.net.clip(lower=0).sum() / max(1e-15, -t.net.clip(upper=0).sum()),
    )
    for k in "gross friction commission paid received funding proxy_bound proxy settlement_count turnover wait_in wait_out".split():
        out[k] = t[k].sum()
    assert (
        abs(
            out["net"]
            - out["gross"]
            + out["friction"]
            + out["commission"]
            - out["funding"]
        )
        < 1e-6
    )
    for prefix in ("mark", "print", "mtm", "mid"):
        if prefix + "_dd" in t:
            prev = np.maximum.accumulate(np.r_[initial, t[prefix + "_high"].values])[
                :-1
            ]
            out[prefix + "_dd"] = max(
                (1 - t[prefix + "_low"].values / prev).max(), t[prefix + "_dd"].max()
            )
    if "min_margin" in t:
        out["min_margin"] = t.min_margin.min()
        out["max_entry_risk"] = t.max_entry_risk.max()
    return out
