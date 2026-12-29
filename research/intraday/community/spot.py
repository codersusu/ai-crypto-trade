"""Follow the three-hour community strategy on public spot minutes.

All fills and cash flows are explicit. BTCUSD on the author's own venue is
unknown. This is BTCUSDT and includes the long overnight legs.
"""

from __future__ import annotations

import argparse
from datetime import date
import numpy as np
import pandas as pd
from public_data import SPOT_WARM, D0, D1, HOLD_STOP, T
from bars import minute, collapse, ema3

S = "BTCUSDT"
STEP = 0.00001
FEE = 0.001
CASH = 1000.0
PUB_END = date(2026, 7, 9)
CASES = {"executable": (1, 1, 60, 0.01), "chart": (0, 0, 1, None)}
WEIGHTS = {"EMA3": 0.75, "HOLD75": 0.75, "HOLD100": 1.0}


def intervals(extra):
    if extra:
        return {"december": (D1, HOLD_STOP)}
    return {
        "posted": (date(2019, 1, 1), PUB_END),
        "published": (PUB_END, D1),
        "whole": (D0, D1),
        "late": (date(2025, 1, 1), D1),
        "early": (D0, date(2024, 1, 1)),
        **{
            str(y): (date(y, 1, 1), min(date(y + 1, 1, 1), PUB_END))
            for y in range(2019, 2027)
        },
    }


def fmt(idx):
    return int(idx + (SPOT_WARM - date(1970, 1, 1)).days * 1440)


def inputs(x):
    bars = collapse(x, 180)
    buy, sell = ema3(bars)
    valid = bars.volume.gt(0).to_numpy()
    return tuple((np.flatnonzero(y.to_numpy() & valid) + 1) * 180 for y in (buy, sell))


def execute(x, buys, sells, a, b, rule, scenario, fee_at=None):
    delay, impact, reserve, cap = CASES[scenario]
    events = []
    pairs = []
    cash = CASH
    order_count = cancel = short_buy = 0
    start = (a - SPOT_WARM).days * 1440
    r = (b - SPOT_WARM).days * 1440
    assert 0 < start < r <= len(x)
    k = start
    hold = rule != "EMA3"
    last = r - reserve
    while k < last - delay:
        if hold:
            if k != start:
                break
            sig = k
        else:
            idx = buys.searchsorted(k)
            if idx == len(buys) or buys[idx] + delay >= last:
                break
            sig = int(buys[idx])
        order_count += 1
        ref = x[sig - 1, 3]
        if not (ref > 0):
            if hold:
                raise ValueError(f"No prior close {a}")
            k = sig + 1
            cancel += 1
            continue
        budget = cash * WEIGHTS[rule]
        want = int(budget / (ref * STEP))
        assert want * STEP * ref >= 10.0
        before = cash
        lots = 0
        entry_qty = 0
        fees = cost = gross = 0.0
        for m in range(sig + delay, min(sig + delay + 60, last)):
            p = x[m, 0]
            if not (x[m, 4] > 0 and p > 0):
                continue
            px = p * (1 + impact / 10000)
            rate = FEE if fee_at is None else fee_at(m)
            left = int(cash / (px * STEP * (1 + rate)))
            q = min(want - lots, left)
            if cap:
                q = min(q, int(x[m, 4] * cap / STEP))
            if q <= 0:
                continue
            if lots == 0:
                first = m
            lots += q
            nominal = px * STEP * q
            paid = rate * nominal
            fees += paid
            cost += (px - p) * STEP * q
            gross -= p * STEP * q
            cash -= nominal + paid
            events.append((m, q, -nominal - paid, p, px, paid, sig, len(pairs)))
            if lots == want or cash < px * STEP * (1 + rate):
                break
        if not lots:
            k = sig + delay + 60
            cancel += 1
            if hold:
                break
            continue
        if lots < want:
            short_buy += 1
        entry_qty = lots
        exit_signal = last - delay
        reason = "end"
        if not hold:
            i = sells.searchsorted(m, side="right")
            if i < len(sells) and sells[i] < exit_signal:
                exit_signal = int(sells[i])
                reason = "signal"
        assert exit_signal > first
        for n in range(exit_signal + delay, r):
            p = x[n, 0]
            if not (x[n, 4] > 0 and p > 0):
                continue
            rate = FEE if fee_at is None else fee_at(n)
            px = p * (1 - impact / 10000)
            q = min(lots, int(x[n, 4] * cap / STEP)) if cap else lots
            if q <= 0:
                continue
            if lots == entry_qty:
                assert lots * STEP * p >= 10.0
            lots -= q
            nominal = px * STEP * q
            paid = rate * nominal
            fees += paid
            cost += (p - px) * STEP * q
            gross += p * STEP * q
            cash += nominal - paid
            events.append((n, -q, nominal - paid, p, px, paid, exit_signal, len(pairs)))
            if lots == 0:
                break
        if lots:
            raise RuntimeError(f"Unclosed {lots} lots: {b} {rule}")
        pairs.append(
            dict(
                entry_signal=fmt(sig),
                entry=fmt(first),
                exit_signal=fmt(exit_signal),
                exit=fmt(n),
                reason=reason,
                units=entry_qty,
                wanted=want,
                minutes=n - first,
                gross=gross,
                fee=fees,
                impact=cost,
                net=cash - before,
                nav=cash,
            )
        )
        assert abs(cash - before - gross + cost + fees) < 1e-7
        k = n + 1
    return (
        events,
        pairs,
        dict(cash=cash, requested=order_count, missed=cancel, smaller=short_buy),
    )


def mark(x, events, a, b):
    start = (a - SPOT_WARM).days * 1440
    stop = (b - SPOT_WARM).days * 1440
    y = x[start:stop]
    net = np.zeros(len(y))
    units = np.zeros(len(y), dtype="i8")
    for t, q, delta, p, px, fee, sig, _ in events:
        assert sig <= t < stop and sig >= start and p == x[t, 0] and x[t, 4] > 0
        assert abs(delta + STEP * q * px + fee) < 1e-8
        net[t - start] += delta
        units[t - start] += q
    np.cumsum(net, out=net)
    net += CASH
    np.cumsum(units, out=units)
    assert units.min() >= 0 and units[-1] == 0 and net.min() >= -1e-8
    close = pd.Series(y[:, 3]).ffill().fillna(x[start - 1, 3]).to_numpy()
    coin = units * STEP
    nav = net + coin * close
    high = net + coin * np.where(y[:, 1] > 0, y[:, 1], close)
    low = net + coin * np.where(y[:, 2] > 0, y[:, 2], close)
    hwm = np.maximum(CASH, np.maximum.accumulate(high))
    worst = (1 - low / hwm).max()
    daily = nav[1439::1440].copy()

    def dd(v):
        return (1 - v / np.maximum(CASH, np.maximum.accumulate(v))).max()

    return dict(
        dd_3h=dd(nav[179::180]),
        dd_daily=dd(daily),
        dd_min=dd(nav),
        stress=worst,
        exposure=(units > 0).mean(),
        missing_held=((units > 0) & ~np.isfinite(y[:, 3])).sum(),
    ), daily


def ratio(n, d):
    return n / d if d else np.nan


def summarize(meta, ev, tr, res, x, a, b):
    risk, daily = mark(x, ev, a, b)
    assert abs(res["cash"] - daily[-1]) < 1e-7
    net = np.array([v["net"] for v in tr])
    dur = np.array([v["minutes"] / 60 for v in tr])
    days = len(daily)
    r = dict(
        **meta,
        start=str(a),
        stop=str(b),
        days=days,
        **res,
        **risk,
        trades=len(tr),
        fills=len(ev),
        win=ratio((net > 0).sum(), len(net)),
        pf=ratio(net[net > 0].sum(), -net[net < 0].sum()),
        median_hours=np.median(dur) if len(dur) else np.nan,
        max_hours=max(dur, default=np.nan),
        over4h=int((dur > 4).sum()),
        over24h=int((dur > 24).sum()),
        net_over4h=net[dur > 4].sum(),
        net_over24h=net[dur > 24].sum(),
        biggest=max(net, default=np.nan),
        worst=min(net, default=np.nan),
        gross=sum(v["gross"] for v in tr),
        fees=sum(v["fee"] for v in tr),
        impact=sum(v["impact"] for v in tr),
        total=res["cash"] / CASH - 1,
        cagr=(res["cash"] / CASH) ** (365 / days) - 1 if days >= 365 else np.nan,
    )
    return r, daily


def save(rows, name):
    f = pd.DataFrame(rows)
    gz = name.endswith(".gz")
    f.to_csv(
        T / name,
        index=False,
        float_format="%.12g",
        compression={"method": "gzip", "mtime": 0} if gz else None,
    )


def run(extra):
    x, audit = minute(S, "spot", extra)
    bought, sold = inputs(x)
    prefix = "dec_" if extra else ""
    if extra:
        audit = [p for p in audit if p["tag"].startswith("2026-12")]
    save(audit, prefix + "spot_clock.csv")
    out = []
    trades = []
    ledger = []
    days = []
    for period, (a, b) in intervals(extra).items():
        for rule in WEIGHTS:
            for scenario in CASES:
                ev, tr, res = execute(x, bought, sold, a, b, rule, scenario)
                tag = dict(period=period, rule=rule, scenario=scenario)
                row, daily = summarize(tag, ev, tr, res, x, a, b)
                out.append(row)
                for v in tr:
                    trades.append({**tag, **v})
                for t, q, delta, p, px, fee, sig, no in ev:
                    ledger.append(
                        dict(
                            **tag,
                            pair=no,
                            signal=fmt(sig),
                            fill=fmt(t),
                            units=q,
                            amount=delta,
                            reference=p,
                            px=px,
                            fee=fee,
                        )
                    )
                if scenario == "executable":
                    for i, v in enumerate(daily):
                        days.append(
                            dict(**tag, day=str(a + i * date.resolution), nav=v)
                        )
        print(period, "reconciled", flush=True)
    save(out, prefix + "spot.csv")
    save(trades, prefix + "spot_trades.csv.gz")
    save(ledger, prefix + "spot_ledger.csv.gz")
    save(days, prefix + "spot_daily.csv.gz")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("period", choices=("history", "december"))
    run(parser.parse_args().period == "december")
