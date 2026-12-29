"""Month-boundary cash carry for a rule chosen *before* the trading month."""

from __future__ import annotations

import ctypes as ct
from functools import lru_cache
import hashlib
import subprocess as sp
import math
import numpy as np
import pandas as pd
from execution import DAY, DAYS, TRADES, FILLS, STEP
from quotes import CACHE, ROOT
from ledger import largest_delta


@lru_cache(maxsize=1)
def compiler():
    s = (ROOT / "account.cpp").read_text()
    for before, after in [
        ("fills};", "fills, args[12], args[12]};"),
        ("double cash = 1000.;", "double cash = args[12];"),
    ]:
        if s.count(before) != 1:
            raise RuntimeError(f"review simulator at {before}")
        s = s.replace(before, after)
    src = s.encode()
    CACHE.mkdir(parents=True, exist_ok=True)
    lib = CACHE / f"choice_{hashlib.sha256(src).hexdigest()[:16]}.so"
    if not lib.exists():
        sp.run(
            [
                "g++",
                "-std=c++17",
                "-DCHANNEL_REPLAY",
                "-O3",
                "-shared",
                "-fPIC",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-x",
                "c++",
                "-o",
                str(lib),
                "-",
            ],
            input=src,
            check=True,
        )
    f = ct.CDLL(str(lib)).replay
    f.argtypes = [ct.c_void_p] * 10
    f.restype = ct.c_int
    return f


def audit(days, r, f, case, y, seconds, cash):
    """Independent inventory, fees, sizing, funding and mark calculation."""
    t = f.second.to_numpy("i8")
    units = f.lots.to_numpy("i8")
    q = units * STEP
    lot = np.r_[0, units.cumsum()]
    entry = lot[:-1] == 0
    exit_ = lot[1:] == 0
    assert (np.diff(t) > 0).all() and (t >= 0).all() and (t < len(seconds)).all()
    assert lot[-1] == 0 and (units != 0).all()
    assert (t >= f.request).all() and np.array_equal(f.why.eq(0), entry)
    np.testing.assert_array_equal(entry.cumsum() - 1, f.trade)
    np.testing.assert_array_equal(r.entry, t[entry])
    np.testing.assert_array_equal(r.exit, t[exit_])
    assert (np.abs(lot[1:][~entry]) < np.abs(lot[:-1][~entry])).all()
    tick = seconds[t]
    p = tick[:, 0] * 1.0e-4
    assert (p > 0).all() and (np.abs(q) * p <= tick[:, 4] * 0.01 + 1.0e-6).all()
    price = p * (1 + np.sign(units) * case.cost * 1.0e-4)
    fee = abs(price * q) * case.fee * 1.0e-4
    largest_delta(fee, f.fee)
    largest_delta(price, f.price)
    largest_delta(p, f.reference)
    settle = y[y[:, 3] >= 0]
    at = settle[:, 3].astype("i8")
    sizes = lot[t.searchsorted(at)]
    income = -sizes * STEP * settle[:, 4] * settle[:, 5]
    cumulative = np.r_[0.0, income.cumsum()]
    funding = cumulative[at.searchsorted(t, "right")]
    fiat = np.r_[cash, cash + np.cumsum(-q * price - fee)]
    free = fiat[:-1][entry] + funding[entry]
    plan = y[r.minute.to_numpy("i8")]
    limit = np.minimum(free * 0.25, plan[:, 1] * 0.001)
    np.testing.assert_array_equal(np.floor(limit / (plan[:, 0] * STEP)), r.want)
    assert (r.want * plan[:, 0] * STEP >= plan[:, 2] - 1e-6).all() and (
        r.lots <= r.want
    ).all()
    end = np.arange(1, len(days) + 1) * DAY
    ix = t.searchsorted(end)
    nav = (
        fiat[ix]
        + lot[ix] * STEP * y[end // 60 - 1, 8]
        + cumulative[at.searchsorted(end)]
    )
    largest_delta(sizes.astype(bool).sum(), days.settlements.sum())
    largest_delta(-q @ p, days.gross.sum())
    largest_delta(q @ (price - p), days.cost.sum())
    largest_delta(days.fee.sum(), fee.sum())
    largest_delta(days.received.sum() - days.paid.sum(), income.sum())
    largest_delta(lot[ix], days.open)
    return dict(
        nav_error=largest_delta(nav, days.nav),
        entry_error=largest_delta(free, r.before),
        cash_error=largest_delta((fiat[1:] + funding)[exit_], r.after),
    )


def replay(signal, seconds, y, case, cash):
    nt = len(signal.tickets)
    n = len(y) // 1440
    assert math.isfinite(cash) and cash > 0 and n > 0
    assert not case.adverse and case.cap and case.delay in (2, 10, 120)
    assert case.cost >= 0 and case.fee >= 0
    assert y.shape == (n * 1440, 10) and seconds.shape == (n * DAY, 5)
    assert signal.tickets.shape == (nt, 7)
    assert (
        np.isfinite(signal.tickets).all()
        and np.isin(signal.tickets[:, 6], range(9)).all()
    )
    assert (np.abs(signal.tickets[:, 1]) == 1).all()
    minutes = signal.tickets[:, 0]
    assert (np.diff(minutes) > 0).all() and ((minutes >= 0) & (minutes < len(y))).all()
    for ar in (signal.long_close, signal.short_close):
        assert ar.ndim == 1 and (np.diff(ar) > 0).all()
    cap = max(2000, 4 * nt)
    while True:
        d = np.zeros((n, len(DAYS)))
        d[:, [4, 6]] = np.inf
        r = np.zeros((nt, len(TRADES)))
        f = np.empty((cap, len(FILLS)))
        used = np.zeros(2, dtype="i4")
        args = np.array(
            [
                0,
                n,
                case.delay,
                case.fee,
                case.cost,
                0,
                1,
                cap,
                nt,
                len(signal.long_close),
                len(signal.short_close),
                0,
                cash,
            ],
            dtype="f8",
        )
        blocks = (
            args,
            seconds,
            y,
            signal.tickets,
            signal.long_close,
            signal.short_close,
            d,
            r,
            f,
            used,
        )
        for a, k in zip(blocks, "diddii" + "dddi", strict=True):
            assert a.dtype == np.dtype("i4" if k == "i" else "f8")
            assert a.flags.c_contiguous and a.flags.aligned
        rc = compiler()(*(a.ctypes.data for a in blocks))
        if rc == -1 and cap < 5000000:
            cap *= 2
            continue
        if rc != 0:
            raise ValueError((rc, n, case, cash))
        break
    assert np.isfinite(d).all()
    days = pd.DataFrame(d, columns=DAYS, index=pd.RangeIndex(n, name="day"))
    trades = pd.DataFrame(r[: used[0]].copy(), columns=TRADES)
    fills = pd.DataFrame(f[: used[1]].copy(), columns=FILLS)
    assert days.open.iat[-1] == 0 and days.entries.sum() == days.exits.sum() == len(
        trades
    )
    assert (days.margin > 0).all() and (days.nav > 0).all()
    assert (trades.entry == trades.minute * 60 + case.delay).all()
    assert (trades.exit > trades.entry).all()
    check = audit(days, trades, fills, case, y, seconds, cash)
    return days, trades, fills, check
