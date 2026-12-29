"""Walk-forward clock tests using the unmodified signed-fill account."""

from datetime import date
import numpy as np
import pandas as pd

from recipes import W, Signals
from public_data import T, D1
from market import csv
from execution import DAYS, TRADES, FILLS, DAY, Case, compiler
from research import stat
from ledger import verify
from uncertainty import weights, logret, inference
from orb_markets import binance, FIRST as BASE
from clock_data import EVAL, FIRST
from clock_models import read, walk, inputs, NAMES, PUBLICATION
from clock_short import outcomes


def replay(book, seconds, y, case, start, stop):
    # The original entry point limits available delays to 2,10,120.
    # This thin binding calls the same binary for the extra clocks.
    nt = len(book.tickets)
    assert 0 <= start < stop <= len(y) // 1440 and stop * DAY <= len(seconds)
    assert case.delay in (2, 12, 20, 62, 130) and min(case.cost, case.fee) >= 0
    assert y.shape == (len(seconds) // 60, 10) and seconds.shape[1:] == (5,)
    assert book.tickets.shape == (nt, 7)
    assert book.long_close.size == book.short_close.size == 0
    assert np.isfinite(book.tickets).all() and (book.tickets[:, 2:] == 0).all()
    stamp = book.tickets[:, 0]
    assert ((stamp >= 0) & (stamp < len(y)) & (stamp == np.floor(stamp))).all()
    assert (np.diff(stamp) > 0).all() and (np.abs(book.tickets[:, 1]) == 1).all()
    capacity = max(2000, 4 * nt)
    while True:
        days = np.zeros((stop - start, len(DAYS)))
        days[:, [4, 6]] = np.inf
        tr = np.zeros((nt, len(TRADES)))
        journal = np.empty((capacity, len(FILLS)))
        n = np.zeros(2, dtype="i4")
        args = np.array(
            [
                start,
                stop,
                case.delay,
                case.fee,
                case.cost,
                case.adverse,
                case.cap,
                capacity,
                nt,
                0,
                0,
                0,
            ],
            dtype="f8",
        )
        blocks = (
            args,
            seconds,
            y,
            book.tickets,
            book.long_close,
            book.short_close,
            days,
            tr,
            journal,
            n,
        )
        for a, k in zip(blocks, "diddiidddi", strict=True):
            assert a.flags.c_contiguous and a.flags.aligned
            assert a.dtype == np.dtype("i4" if k == "i" else "f8")
        result = compiler()(*(a.ctypes.data for a in blocks))
        if result == -1 and capacity < 5000000:
            capacity *= 2
            continue
        if result or not (0 <= n[0] <= nt and 0 <= n[1] <= capacity):
            raise ValueError((result, case, start, stop))
        break
    d = pd.DataFrame(days, columns=DAYS, index=pd.RangeIndex(start, stop, name="day"))
    r = pd.DataFrame(tr[: n[0]].copy(), columns=TRADES)
    f = pd.DataFrame(journal[: n[1]].copy(), columns=FILLS)
    assert np.isfinite(days).all() and d.nav.gt(0).all()
    assert d.open.iloc[-1] == 0 and d.entries.sum() == d.exits.sum() == len(r)
    assert len(f) == len(r) + r.parts.sum()
    assert np.all(r.exit > r.entry) and (r.exit < stop * DAY).all()
    assert np.all(r.minute.to_numpy()[1:] * 60 > r.exit.to_numpy()[:-1])
    np.testing.assert_allclose(
        r.after - r.before,
        r.gross - r.cost - r.fee - r.paid + r.received,
        atol=1.0e-7,
        rtol=1.0e-10,
    )
    np.testing.assert_allclose(
        d.nav, 1000 + d.cash_delta.cumsum() + d.carry, atol=1.0e-7, rtol=1.0e-10
    )
    return d, r, f


def tickets(when, side, name):
    has = side != 0
    a = np.zeros((np.sum(has), 7))
    a[:, 0] = when[has] + (5 if name == "CLOCK05" else 0)
    a[:, 1] = side[has]
    return Signals(a, np.empty(0, dtype="i4"), np.empty(0, dtype="i4"))


def settings(name):
    delays = (62, 130) if name == "FLOW60" else (12, 20, 62, 130)
    delay = delays[0]
    return dict(
        standard=Case(delay=delay),
        low=Case(4.5, 1, delay),
        gross=Case(0, 0, delay),
        stress=Case(5, 7, delay),
        no_size_limit=Case(delay=delay, cap=False),
        **{f"wait{t}": Case(delay=t) for t in delays[1:]},
    )


def run(c):
    s = c + "USDT"
    m, y, _ = binance(c, "USDT", D1)
    first = (FIRST - BASE).days
    quarters = (EVAL - FIRST).days * 96
    idx = slice(quarters, None)
    x = m.bars[W + first * 1440 :]
    target, flow, features = inputs(x, read(s))
    prediction, components, signals, train = walk(target, flow, features)
    minutes = first * 1440 + np.arange(len(target)) * 15
    results = outcomes(m.seconds, y, minutes[idx], target[idx], prediction[idx], s)
    results["fits"] = train
    assert (
        train.month.iloc[0] == "2024-11"
        and train.month.iloc[-1] == "2026-11"
        and len(train) == 25
    )
    for row in train.itertuples():
        k = (date.fromisoformat(row.month + "-01") - FIRST).days * 96
        a = slice(k, k + row.test)
        valid = np.isfinite(components[a, 3:]).all(axis=1)
        np.testing.assert_allclose(
            components[a, 3:][valid].sum(axis=1) + row.flow_mean,
            flow[a, 0][valid],
            atol=1e-10,
        )
    logs = []
    accounting = []
    daily = []
    for j, name in enumerate(NAMES):
        book = tickets(minutes[idx], signals[idx, j], name)
        for period, d0 in (("whole", EVAL), ("published", PUBLICATION)):
            k = (d0 - BASE).days
            for kind, case in settings(name).items():
                d, r, f = replay(book, m.seconds, y, case, k, m.days)
                cfg = dict(
                    rule=name,
                    period=period,
                    scenario=kind,
                    delay=case.delay,
                    commission_bp=case.fee,
                    slippage_bp=case.cost,
                    cap=case.cap,
                )
                rec = stat(d, r)
                rec.update(start=str(d0), stop=str(D1))
                logs.append({**cfg, **rec})
                accounting.append({**cfg, **verify(d, r, f, case, y, m.seconds)})
                if period == "whole" and kind == "standard":
                    daily.append(
                        d.assign(
                            date=pd.date_range(d0, D1, inclusive="left"), rule=name
                        )
                    )
    results.update(
        performance=pd.DataFrame(logs),
        accounting=pd.DataFrame(accounting),
        daily=pd.concat(daily, ignore_index=True),
    )
    return {k: v.assign(asset=c) for k, v in results.items()}


def run_both():
    data = []
    for c in ("BTC", "ETH"):
        data.append(run(c))
        print(c, "complete", flush=True)
    records = {k: pd.concat([z[k] for z in data], ignore_index=True) for k in data[0]}
    nav = records["daily"].pivot(index="date", columns=["asset", "rule"], values="nav")
    lr = logret(nav.to_numpy())
    assert lr.shape == ((D1 - EVAL).days, 12)
    ci = []
    for block in (30, 90):
        z = inference(lr, 365, block, weights(len(lr), block))
        z[["asset", "rule"]] = nav.columns.to_frame(index=False)
        ci.append(z)
    records["uncertainty"] = pd.concat(ci, ignore_index=True)
    for k, out in records.items():
        csv(out, T / ("clock_" + k + ".csv" + (".gz" if len(out) > 200 else "")))


if __name__ == "__main__":
    run_both()
