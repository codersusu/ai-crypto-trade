"""Time and cost scenarios, mark inputs and the event simulator's array interface."""

from __future__ import annotations

import ctypes as ct
from dataclasses import dataclass
from datetime import date
import functools
import subprocess as sp
import numpy as np
import pandas as pd
from quotes import CACHE, ROOT, sha, D0
from recipes import W

DAY = 86400
STEP = 0.001
DAYS = (
    "cash_delta carry nav high low stress margin max_exposure gross cost fee paid received turnover "
    "settlements proxy_error signals overlap attempts stale too_small no_tape no_capacity partial "
    "entries exits open exposed_seconds trims exit_wait submin barrier_conflicts"
).split()
TRADES = (
    "minute side entry exit want lots entry_px exit_px stop target before after gross cost fee paid "
    "received turnover settlements proxy_error high low first_partial reason close_request parts exit_wait conflict"
).split()
FILLS = "trade second lots reference price fee realized cash why request".split()
WHY = ("entry", "time", "indicator", "stop", "target", "trim", "end", "gap")
assert (len(DAYS), len(TRADES), len(FILLS)) == (32, 28, 10)


@dataclass(frozen=True)
class Case:
    fee: float = 5.0
    cost: float = 1.0
    delay: int = 2
    adverse: bool = False
    cap: bool = True


CASES = {
    "standard": Case(),
    "gross": Case(0, 0),
    "low_fee": Case(4.5, 0),
    "fee_only": Case(5, 0),
    "stress": Case(5, 7),
    "worst_print": Case(adverse=True),
    "wait10": Case(delay=10),
    "wait120": Case(delay=120),
    "no_size_limit": Case(cap=False),
    "hurdle2": Case(2, 0),
}


def floors(s, days):
    calendar = np.arange(days)

    def since(t):
        return calendar >= (date.fromisoformat(t) - D0).days

    return np.repeat(
        np.where(
            since("2023-11-02"),
            np.where(since("2026-04-15"), 50.0, 100.0) if s == "BTCUSDT" else 20.0,
            5.0,
        ),
        1440,
    )


def grid(m):
    """Previous minute for sizing, current mark range is purely diagnostic."""
    n = m.days * 1440
    x = m.bars
    y = np.zeros((n, 10))
    y[:, 0] = x[W - 1 : -1, 3]
    y[:, 1] = x[W - 1 : -1, 5]
    y[:, 2] = floors(m.symbol, m.days)
    y[:, 3] = -1.0
    z = m.rates
    i = z.sec.to_numpy(dtype=np.int64) // 60
    y[i, 3] = z.sec
    y[i, 4] = z.rate
    y[i, 5] = z.px
    y[i, 9] = np.where(
        z.proxy, np.maximum(np.abs(z.px - z.hi), np.abs(z.px - z.lo)), 0.0
    )
    h = np.fmax(x[W:, 1], m.marks[:, 1])
    low = np.fmin(x[W:, 2], m.marks[:, 2])
    mark = np.where(m.marks[:, 3] > 0, m.marks[:, 3], x[W:, 3])
    y[:, 8] = pd.Series(mark).ffill().fillna(x[W - 1, 3])
    y[:, 6] = np.fmax(h, y[:, 8])
    y[:, 7] = np.fmin(low, y[:, 8])
    assert np.isfinite(y[:, 2:]).all() and (y[:, 6:9] > 0).all()
    return y


@functools.lru_cache(maxsize=2)
def compiler(channels=False):
    source = ROOT / "account.cpp"
    CACHE.mkdir(exist_ok=True, parents=True)
    key = "channels" if channels else "account"
    lib = CACHE / f"{key}_{sha(source)[:14]}.so"
    if not lib.exists():
        sp.run(
            [
                "g++",
                "-std=c++17",
                *(["-DCHANNEL_REPLAY"] if channels else []),
                "-O3",
                "-shared",
                "-fPIC",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-o",
                str(lib),
                str(source),
            ],
            check=True,
        )
    f = ct.CDLL(str(lib)).replay
    f.argtypes = [ct.c_void_p] * 10
    f.restype = ct.c_int
    return f


def replay(
    book, seconds, y, case, start, stop, *, trace=True, hold=False, channels=False
):
    """All days relative to D0, [start,stop). Strict dimensions before FFI."""
    nt, root = len(book.tickets), start
    assert 0 <= start < stop <= len(y) // 1440 and stop * DAY <= len(seconds)
    assert case.delay in (2, 10, 120) and case.cost >= 0 and case.fee >= 0
    assert y.shape == (len(seconds) // 60, 10) and seconds.shape[1:] == (5,)
    assert book.tickets.shape == (nt, 7)
    assert book.long_close.ndim == 1 and book.short_close.ndim == 1
    assert np.isfinite(book.tickets).all()
    assert np.isin(book.tickets[:, 6], range(9 if channels else 3)).all()
    assert ((book.tickets[:, 0] >= 0) & (book.tickets[:, 0] < len(y))).all()
    assert (np.abs(book.tickets[:, 1]) == 1).all()
    assert (np.diff(book.tickets[:, 0]) > 0).all()
    assert (np.diff(book.long_close) > 0).all() and (
        np.diff(book.short_close) > 0
    ).all()
    # Arrays may have a zero-length sentinel for a period with no eligible signals.
    capacity = max(2000, 4 * nt) if trace else 0
    while True:
        days = np.zeros((stop - root, len(DAYS)))
        days[:, [4, 6]] = np.inf
        trades = np.zeros((nt, len(TRADES)))
        fills = np.empty((capacity, len(FILLS)))
        used = np.zeros(2, dtype=np.int32)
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
                len(book.long_close),
                len(book.short_close),
                hold,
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
            trades,
            fills,
            used,
        )
        for a, k in zip(blocks, "did dii dddi".replace(" ", ""), strict=True):
            assert a.flags.c_contiguous and a.flags.aligned
            assert a.dtype == np.dtype("i4" if k == "i" else "f8")
        result = compiler(channels)(*(a.ctypes.data for a in blocks))
        if result == -1 and capacity < 5000000:
            capacity *= 2
            continue
        if result != 0:
            raise ValueError((result, start, stop, case, hold))
        break
    d = pd.DataFrame(days, columns=DAYS, index=pd.RangeIndex(start, stop, name="day"))
    r = pd.DataFrame(trades[: used[0]].copy(), columns=TRADES)
    f = pd.DataFrame(fills[: used[1]].copy(), columns=FILLS)
    assert np.isfinite(days).all() and d.nav.gt(0).all()
    assert d.open.iloc[-1] == 0 and d.entries.sum() == d.exits.sum() == len(r)
    if trace:
        assert len(f) == len(r) + r.parts.sum()
    if len(r):
        assert np.all(r.entry == r.minute * 60 + case.delay)
        assert np.all(r.exit > r.entry) and (r.exit < stop * DAY).all()
        assert np.all(r.minute.to_numpy()[1:] * 60 > r.exit.to_numpy()[:-1])
        assert np.isclose(r.after.iloc[-1], d.nav.iloc[-1], rtol=0, atol=1.0e-6)
        np.testing.assert_allclose(
            r.after - r.before,
            r.gross - r.cost - r.fee - r.paid + r.received,
            atol=1e-7,
            rtol=1e-10,
        )
    np.testing.assert_allclose(
        d.nav, 1000 + d.cash_delta.cumsum() + d.carry, atol=1e-7, rtol=1e-10
    )
    return d, r, f
