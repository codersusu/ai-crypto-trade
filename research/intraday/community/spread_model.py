"""Two-leg minute execution. Process one chronological portfolio at a time."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import pandas as pd
from spread_signals import W


@dataclass(frozen=True)
class Case:
    delay: int = 1
    fee: float = 5
    major: float = 1
    other: float = 3
    participation: float = 0.01

    def impact(self, c):
        return self.major if c in ("BTC", "ETH") else self.other


CASES = {
    "standard": Case(),
    "gross": Case(fee=0, major=0, other=0),
    "fee_only": Case(major=0, other=0),
    "discount": Case(fee=4.5, major=0, other=0),
    "stress": Case(major=7, other=7),
    "wait2": Case(delay=2),
    "wait7": Case(delay=7),
    "thin": Case(participation=0.001),
}


def size(a, b, t, cash):
    p1, p2 = (x.reference[W + t - 1] for x in (a, b))
    if not (p1 > 0 and p2 > 0):
        return 0, 0
    lim = min(cash * 0.25, a.turnover[W + t - 1] * 0.001, b.turnover[W + t - 1] * 0.001)
    q1 = math.floor(lim / (a.step * p1))
    u = q1 * a.step * p1
    q2 = math.floor(u / (b.step * p2))
    v = q2 * b.step * p2
    if (
        u + 1e-8 < a.limit[t // 1440]
        or v + 1e-8 < b.limit[t // 1440]
        or abs(u - v) > 0.05 * u + 1e-8
    ):
        return 0, 0
    return q1, q2


def fill(x, t, requested, frac):
    p = x.opened[t]
    if not requested or not (p > 0):
        return 0
    max_lots = int(x.turnover[W + t] * frac / (x.step * p))
    return max(-max_lots, min(requested, max_lots))


def coupon(x, left, right, lots):
    if not lots:
        return 0.0
    i, j = x.minute.searchsorted((left, right), "right")
    return -x.step * lots * (x.prefix[j] - x.prefix[i])


def due(signal, e, sign, delay, cut):
    times = signal.close_long if sign > 0 else signal.close_short
    k = times.searchsorted(e, "right")
    end = min(e + 240, cut)
    if k < len(times) and times[k] + delay < end:
        return int(times[k]) + delay, "signal"
    return (end, "time") if end == e + 240 else (end, "period")


def price(x, t, qty, c):
    if qty == 0:
        return 0.0, 0.0, 0.0, 0.0
    p = x.opened[t]
    usd = qty * x.step * p
    cost = abs(usd) * c.impact(x.coin) * 1e-4
    turnover = abs(usd + cost)
    return -usd, cost, turnover * c.fee * 1e-4, turnover


def bound(x, i, j, lots):
    if not lots:
        return 0.0, 0.0, 0.0
    q = x.step * lots
    high = np.max(x.high[i : j + 1])
    low = np.min(x.low[i : j + 1])
    worst, best = (q * low, q * high) if lots > 0 else (q * high, q * low)
    return worst, best, 0.1 * abs(q) * high


ORDER = "id t da db raw_a raw_b fee_a fee_b impact turnover funding cash".split()
TRADE = "minute side entry exit want_a want_b qty_a qty_b before after paired failed partial single reason request wait minutes_unpaired low high".split()


def risk(a, b, from_t, t, la, lb, money, ca, cb):
    low, high, margin = bound(a, from_t, t, la)
    x, y, v = bound(b, from_t, t, lb)
    # Charge all adverse funding before the low and all favorable funding before the high.
    # Split long intervals at settlement boundaries to bound interim cash as well.
    lower = money + low + x + min(0.0, ca) + min(0.0, cb)
    upper = money + high + y + max(0.0, ca) + max(0.0, cb)
    return lower, upper, lower - margin - v


def replay(a, b, signal, c, left, right):
    assert 0 <= left < right and right * 1440 <= min(len(a.mark), len(b.mark))
    start = left * 1440
    stop = right * 1440
    cut = stop - 15
    cash = peak = 1000.0
    margin = 1000.0
    stress = 0.0
    fills = []
    trades = []
    ready = start
    count = overlap = skips = empty = 0
    first, last = signal.clock.searchsorted([start, cut - c.delay])
    for minute, side in zip(
        signal.clock[first:last], signal.side[first:last], strict=True
    ):
        t0 = int(minute)
        side = int(side)
        count += 1
        if t0 < ready:
            overlap += 1
            continue
        qa, qb = size(a, b, t0, cash)
        if not qa or not qb:
            skips += 1
            continue
        e = t0 + c.delay
        ready = e + 1
        qty1 = fill(a, e, qa, c.participation)
        qty2 = fill(b, e, qb, c.participation)
        if not (qty1 or qty2):
            empty += 1
            continue
        paired = qty1 > 0 and qty2 > 0
        failed = not paired or abs(qty1 / qa - qty2 / qb) > 0.05 + 1e-12
        partial = qty1 < qa or qty2 < qb
        before = low = high = cash
        request, why = (
            due(signal, e, side, c.delay, cut) if not failed else (e + 1, "unwind")
        )
        la = lb = 0
        prev = t = e
        single_minutes = 0
        while t < stop:
            if t == e:
                da, db = side * qty1, -side * qty2
                carried = 0.0
            else:
                da = fill(a, t, -la, c.participation)
                db = fill(b, t, -lb, c.participation)
                if da == 0 and db == 0:
                    t += 1
                    continue
                single_minutes += int((la == 0) != (lb == 0)) * (t - prev)
                # Revalue each open interval. Split at every payment to avoid
                # netting a later receipt against an earlier adverse extreme.
                cuts = [t]
                if t - prev >= 60:
                    for leg in (a, b):
                        i = leg.minute.searchsorted(prev, "right")
                        j = leg.minute.searchsorted(t)
                        cuts.extend(leg.minute[i:j].tolist())
                carried = 0.0
                for end in sorted(set(cuts)):
                    ca = coupon(a, prev, end, la)
                    cb = coupon(b, prev, end, lb)
                    worst, best, reserve = risk(a, b, prev, end, la, lb, cash, ca, cb)
                    low = min(low, worst)
                    high = max(high, best)
                    peak = max(peak, best)
                    stress = max(stress, 1 - worst / peak)
                    margin = min(margin, reserve)
                    carried += ca + cb
                    cash += ca + cb
                    prev = end
            gross1, impact1, f1, u1 = price(a, t, da, c)
            gross2, impact2, f2, u2 = price(b, t, db, c)
            cash += gross1 + gross2 - impact1 - impact2 - f1 - f2
            la += da
            lb += db
            assert la * side >= 0 and lb * side <= 0
            fills.append(
                [
                    len(trades),
                    t,
                    da,
                    db,
                    gross1,
                    gross2,
                    f1,
                    f2,
                    impact1 + impact2,
                    u1 + u2,
                    carried,
                    cash,
                ]
            )
            if not (la or lb):
                break
            prev = t
            t = request if t == e else t + 1
        if la or lb:
            raise RuntimeError(("unclosed", a.coin, b.coin, t0, e, la, lb))
        peak = max(peak, cash)
        margin = min(margin, cash)
        stress = max(stress, 1 - cash / peak)
        assert cash > 0 and margin > 0
        ready = t + 1
        trades.append(
            [
                t0,
                side,
                e,
                t,
                qa,
                qb,
                qty1,
                qty2,
                before,
                cash,
                paired,
                failed,
                partial,
                not paired,
                why,
                request,
                t - request,
                single_minutes,
                min(low, cash),
                max(high, cash),
            ]
        )
    assert count == overlap + skips + empty + len(trades)
    f = pd.DataFrame(fills, columns=ORDER)
    r = pd.DataFrame(trades, columns=TRADE)
    report = dict(
        signals=count,
        blocked=overlap,
        skips=skips,
        empty=empty,
        final=cash,
        stress=stress,
        min_buffer=margin,
    )
    return r, f, report


def diff(x, y):
    err = np.max(abs(np.asarray(x, float) - np.asarray(y, float)), initial=0.0)
    assert err < 2.0e-6, err
    return err


def audit(a, b, r, f, c, left, right):
    # Independent quantity / mark ledger with all actual settlement minutes.
    t = f.t.to_numpy("i8")
    ids = f.id.to_numpy("i8")
    starts = np.r_[True, np.diff(ids) > 0] if len(t) else np.array([], bool)
    ends = np.r_[np.diff(ids) > 0, True] if len(t) else np.array([], bool)
    np.testing.assert_array_equal(t[starts], r.entry.to_numpy("i8"))
    np.testing.assert_array_equal(t[ends], r.exit.to_numpy("i8"))
    assert (
        (np.diff(t) > 0).all() and (t >= left * 1440).all() and (t < right * 1440).all()
    )
    assert len(r) == starts.sum() and len(r) == ends.sum()
    horizon = np.arange(left + 1, right + 1) * 1440
    marks = np.zeros(len(horizon))
    active = np.zeros(len(horizon), bool)
    outstanding = np.zeros(len(t), bool)
    running = np.zeros(len(t))
    netcarry = np.zeros(len(t))
    daily_flow = np.zeros(len(horizon))
    cap_error = 0.0
    total_fee = total_impact = gross = 0.0
    counts = ties = proxies = 0
    for x, k in ((a, "a"), (b, "b")):
        units = f["d" + k].to_numpy("i8")
        signed = units * x.step
        held = np.r_[0, np.cumsum(units)]
        assert held[-1] == 0
        outstanding |= held[1:] != 0
        assert (np.abs(held[1:][~starts]) <= np.abs(held[:-1][~starts])).all()
        raw = np.where(units == 0, 0.0, x.opened[t])
        cash_gross = -signed * raw
        gross += cash_gross.sum()
        diff(cash_gross, f["raw_" + k])
        cap_error = max(
            cap_error,
            np.max(abs(cash_gross) - x.turnover[W + t] * c.participation, initial=0.0),
        )
        assert cap_error < 1.0e-6
        price_exec = raw * (1 + np.sign(units) * c.impact(x.coin) / 10000)
        fee = np.abs(signed * price_exec) * c.fee / 10000
        impact = (price_exec - raw) * signed
        total_fee += fee.sum()
        total_impact += impact.sum()
        diff(fee, f["fee_" + k])
        inventory = held[np.searchsorted(t, horizon)]
        marks += inventory * x.step * x.mark[horizon - 1]
        active |= inventory != 0
        q = held[np.searchsorted(t, x.minute)]
        pay = -(q * x.step) * x.coupon
        counts += np.count_nonzero(q)
        ties += np.isin(t[units != 0], x.minute).sum()
        proxies += np.count_nonzero((q != 0) & x.proxy)
        balance = np.r_[0.0, pay.cumsum()]
        netcarry += balance[np.searchsorted(x.minute, t, "right")]
        daily_flow += balance[np.searchsorted(x.minute, horizon)]
        running += np.cumsum(-signed * price_exec - fee)
    np.testing.assert_array_equal(~outstanding, ends)
    coupon_error = diff(netcarry, f.funding.to_numpy(float).cumsum())
    cash_error = diff(1000 + running + netcarry, f.cash.to_numpy(float))
    diff((1000 + running + netcarry)[ends], r.after.to_numpy(float))
    if len(r):
        np.testing.assert_array_equal(r.before.to_numpy()[1:], r.after.to_numpy()[:-1])
        assert r.before.iat[0] == 1000.0
        assert (r.exit > r.entry).all() and (r.entry == r.minute + c.delay).all()
        assert (r.minute.to_numpy()[1:] > r.exit.to_numpy()[:-1]).all()
        assert (r.request - r.entry <= 240).all()
        assert (r.wait >= 0).all()
        np.testing.assert_array_equal(
            r.side.to_numpy() * r.qty_a, f.da.to_numpy()[starts]
        )
        np.testing.assert_array_equal(
            -r.side.to_numpy() * r.qty_b, f.db.to_numpy()[starts]
        )
    nav = 1000 + np.r_[0.0, running][np.searchsorted(t, horizon)] + daily_flow + marks
    assert (nav > 0).all() and not active[-1]
    diff(total_impact, f.impact.sum())
    summary = dict(
        price=gross,
        funding=daily_flow[-1],
        fee=total_fee,
        execution=total_impact,
        settlements=counts,
        collisions=ties,
        proxies=proxies,
        legs=np.count_nonzero(f.da) + np.count_nonzero(f.db),
        cash_error=cash_error,
        capacity_error=cap_error,
        funding_error=coupon_error,
    )
    return nav, active, summary
