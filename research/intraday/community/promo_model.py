"""Effective-date commission at the fill timestamp, including partial exits.

Build an isolated calendar variant of the frozen simulator. The original C++
and Python replay, build flags for primary runs, and stored accounts remain
unchanged. Constant-fee equality tests use the original executable.
"""

from __future__ import annotations

import ctypes as ct
from dataclasses import replace
from datetime import date
import functools
import hashlib
import subprocess as sp
import numpy as np
import pandas as pd
from execution import DAYS, TRADES, FILLS, DAY, Case
from ledger import verify
from quotes import ROOT, CACHE
from orb_data import FIRST

WINDOWS = [
    ("2024-01-04 00:00", 4.5, 0),
    ("2024-04-03 12:30", 1.7, 0),
    ("2024-07-03 12:30", 5.0, 0),
    ("2025-03-05 06:00", 4.0, 3),
    ("2025-09-11 08:00", 2.75, 8),
    ("2025-12-10 08:00", 4.0, 8),
]


def curve(first: date, days: int, optimistic=False, cautious=False):
    assert first >= FIRST and days > 0
    values = np.full(days * 1440, np.nan)
    origin = pd.Timestamp(first)
    last = 5.0
    for stamp, bp, delay in WINDOWS:
        k = int((pd.Timestamp(stamp) - origin) // pd.Timedelta(minutes=1))
        fee = 1.7 if optimistic and bp == 5.0 else bp
        values[max(k, 0) :] = fee
        if cautious and delay:
            values[max(k, 0) : max(k + delay * 60, 0)] = max(last, fee)
        last = fee
    assert np.isfinite(values).all()
    return values


def scenarios(first: date, days: int):
    calendar = curve(first, days)
    return dict(
        calendar=(Case(), calendar),
        flat5=(Case(), np.full_like(calendar, 5.0)),
        flat4=(Case(), np.full_like(calendar, 4.0)),
        flat17=(Case(), np.full_like(calendar, 1.7)),
        frictionless=(Case(0, 0), np.zeros_like(calendar)),
        stress=(Case(cost=7), calendar),
        wait10=(Case(delay=10), calendar),
        wait120=(Case(delay=120), calendar),
        low_gap=(Case(), curve(first, days, optimistic=True)),
        high_transition=(Case(), curve(first, days, cautious=True)),
    )


def translation():
    src = (ROOT / "account.cpp").read_text()
    edits = [
        ("Fill *journal;", "Fill *journal; const double *calendar;"),
        ("notional * fee,", "notional * (calendar[t/60]/10000.),"),
        ("Fill *fills, I *used)", "Fill *fills, I *used, const double *curve)"),
        ("fills};", "fills,curve};"),
    ]
    for old, new in edits:
        if src.count(old) != 1:
            raise RuntimeError(f"review simulator at {old}")
        src = src.replace(old, new)
    return src


@functools.lru_cache(maxsize=1)
def compiler():
    source = translation().encode()
    lib = CACHE / f"dated_{hashlib.sha256(source).hexdigest()[:16]}.so"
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
            input=source,
            check=True,
        )
    f = ct.CDLL(str(lib)).replay
    f.argtypes = [ct.c_void_p] * 11
    f.restype = ct.c_int
    return f


def dated(book, seconds, y, config, cost, start, stop):
    """Same ABI as execution.replay, one extra read-only 1D minute fee curve."""
    nt = len(book.tickets)
    assert 0 <= start < stop <= len(y) // 1440 and stop * DAY <= len(seconds)
    assert y.shape == (len(seconds) // 60, 10) and seconds.shape[1:] == (5,)
    assert cost.shape == (len(y),) and np.isfinite(cost).all() and (cost >= 0).all()
    assert book.tickets.shape == (nt, 7)
    assert book.long_close.ndim == book.short_close.ndim == 1
    assert (
        np.isfinite(book.tickets).all() and np.isin(book.tickets[:, 6], range(9)).all()
    )
    assert (np.diff(book.tickets[:, 0]) > 0).all() and (
        np.abs(book.tickets[:, 1]) == 1
    ).all()
    assert ((book.tickets[:, 0] >= 0) & (book.tickets[:, 0] < len(y))).all()
    assert config.delay in (2, 10, 120)
    cap = max(2000, 4 * nt)
    while True:
        days = np.zeros((stop - start, len(DAYS)))
        days[:, [4, 6]] = np.inf
        trades = np.zeros((nt, len(TRADES)))
        fills = np.empty((cap, len(FILLS)))
        used = np.zeros(2, dtype="i4")
        args = np.array(
            [
                start,
                stop,
                config.delay,
                0.0,
                config.cost,
                config.adverse,
                config.cap,
                cap,
                nt,
                len(book.long_close),
                len(book.short_close),
                0,
            ],
            dtype="f8",
        )
        arrays = (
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
            cost,
        )
        for a, k in zip(arrays, "diddiidddid", strict=True):
            assert a.flags.c_contiguous and a.flags.aligned
            assert a.dtype == np.dtype("i4" if k == "i" else "f8")
        result = compiler()(*(a.ctypes.data for a in arrays))
        if result == -1 and cap < 5000000:
            cap *= 2
            continue
        if result != 0:
            raise ValueError((result, start, stop, config))
        break
    d = pd.DataFrame(days, columns=DAYS, index=pd.RangeIndex(start, stop, name="day"))
    r = pd.DataFrame(trades[: used[0]].copy(), columns=TRADES)
    f = pd.DataFrame(fills[: used[1]].copy(), columns=FILLS)
    assert np.isfinite(days).all() and d.nav.gt(0.0).all()
    assert d.open.iloc[-1] == 0 and d.entries.sum() == d.exits.sum() == len(r)
    assert len(f) == len(r) + r.parts.sum()
    if len(r):
        assert np.all(r.entry == r.minute * 60 + config.delay)
        assert np.all(r.exit > r.entry) and (r.exit < stop * DAY).all()
        assert np.all(r.minute.to_numpy()[1:] * 60 > r.exit.to_numpy()[:-1])
    applied = cost[f.second.to_numpy("i8") // 60]
    # The independent ledger recomputes all fills, fees, funding and cash.
    check = verify(d, r, f, replace(config, fee=applied), y, seconds)
    return d, r, f, check
