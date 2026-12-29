"""Conditional passive entries with unchanged active exits. No order routing.

This uses a proxy for post-only acceptance and a separate proxy for queue
consumption. It is not a maker fill guarantee. The book check is independent.
"""

from __future__ import annotations

import ctypes as ct
from dataclasses import dataclass, replace
import functools
import hashlib
import subprocess as sp
import numpy as np
import pandas as pd
from execution import DAY, DAYS, TRADES, FILLS, STEP, Case
from ledger import verify
from promo_model import translation
from quotes import CACHE, ROOT


@dataclass(frozen=True)
class Posting:
    maker: float
    cost: float = 1.0
    relax: bool = False
    touch: bool = False
    full: bool = False


def variants(venue):
    x = Posting({"USDT": 2.0, "USDC": 0.0}[venue])
    return {
        "posted": x,
        "fifo": replace(x, full=True),
        "touch": replace(x, touch=True),
        "admit_all": replace(x, relax=True),
        "stress": replace(x, cost=7.0),
        "taker_rate": replace(x, maker=-1.0),
    }


def source():
    """Only the entry and its commission differ from the frozen price engine."""
    text = translation()
    start = text.index("    double budget = min(a.cash")
    end = text.index("    Trade &r = trades[filled];", start)
    text = text[:start] + (ROOT / "post_entry.inc").read_text() + text[end:]
    for old, new in [
        ("I *used, const double *curve)", "I *used, const double *curve, I *outcome)"),
        ("double px = raw *", "double px = why == ENTRY ? raw : raw *"),
        (
            "(calendar[t/60]/10000.)",
            "(why == ENTRY && fee >= 0 ? fee : calendar[t/60]/10000.)",
        ),
        ("r.entry_px / (1 + r.side * impact)", "r.entry_px"),
        ("++attempt.signals;", "++attempt.signals; outcome[i] = -7;"),
        ("++attempt.stale;", "++attempt.stale; outcome[i] = -6;"),
        ("side * live, ENTRY, entry, snap", "side * live, ENTRY, arrival, snap"),
    ]:
        if text.count(old) != 1:
            raise RuntimeError(f"review simulator at {old}")
        text = text.replace(old, new)
    return text.encode()


@functools.lru_cache(maxsize=1)
def compiler():
    data = source()
    CACHE.mkdir(exist_ok=True, parents=True)
    lib = CACHE / f"post_{hashlib.sha256(data).hexdigest()[:16]}.so"
    if not lib.exists():
        sp.run(
            [
                "g++",
                "-x",
                "c++",
                "-std=c++17",
                "-DCHANNEL_REPLAY",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-fPIC",
                "-shared",
                "-O3",
                "-o",
                str(lib),
                "-",
            ],
            input=data,
            check=True,
        )
    fn = ct.CDLL(str(lib)).replay
    fn.argtypes = [ct.c_void_p] * 12
    fn.restype = ct.c_int
    return fn


def price_units(close, side, increment):
    """Integer tick grid, buy rounds down and sell up."""
    assert increment in (100, 1000)
    x = np.rint(np.asarray(close) * 1e4).astype("i8")
    return (
        (x * (10000 - 2 * side) + (side < 0) * (10000 * increment - 1))
        // (10000 * increment)
    ) * increment


def last_before(tape, arrival):
    j = arrival[:, None] - np.arange(1, 6)
    quotes = np.where(j >= 0, tape[np.maximum(0, j), 3], 0)
    return quotes[np.arange(len(j)), np.argmax(quotes > 0, axis=1)]


def penetration(sec, time, side, price, allow_touch):
    """Return offset of first independent hit or 57 when none occurred."""
    result = np.empty(len(time), dtype="i4")
    for j in range(0, len(time), 32768):
        sl = slice(j, j + 32768)
        idx = time[sl, None] + np.arange(2, 57)
        sign = side[sl, None]
        data = sec[idx, np.where(sign > 0, 2, 1)]
        crossed = (data > 0) & (sign * (data - price[sl, None]) < int(allow_touch))
        result[sl] = np.where(crossed.any(axis=1), crossed.argmax(axis=1) + 2, 57)
    return result


class _TradeView:
    """Supply only independently computed maker prices to the cash ledger."""

    def __init__(self, seconds, ts, entry, units):
        self.seconds = seconds
        self.ts = ts
        self.entry = entry
        self.units = units

    def __getitem__(self, ts):
        assert np.array_equal(self.ts, ts)
        z = self.seconds[ts]
        z[self.entry, :4] = self.units[:, None]
        return z


class _GridView:
    """Sizing at the greater of limit and close. Funding and marks are unchanged."""

    def __init__(self, grid, index, units):
        self.grid = grid
        self.index = index
        self.units = units

    def __getitem__(self, ix):
        z = self.grid[ix]
        if isinstance(ix, np.ndarray):
            assert np.array_equal(ix, self.index)
            z[:, 0] = np.maximum(z[:, 0], self.units * 0.0001)
        return z


def audit(book, seconds, y, config, cost, increment, result, d, r, f):
    """Reconstruct eligibility, order clock, fills and cash independently."""
    minute = book.tickets[:, 0].astype("i8")
    time = minute * 60
    side = book.tickets[:, 1].astype("i8")
    start = int(d.index[0]) * DAY
    cut = (int(d.index[-1]) + 1) * DAY - 300
    selected = (time >= start) & (time + 2 < cut)
    assert np.array_equal(result != -9, selected)
    assert (np.diff(minute) > 0).all()
    # A previous position not yet flat at decision time blocks submission.
    entries = r.minute.to_numpy(dtype="i8")
    prev = entries.searchsorted(minute) - 1
    busy = np.r_[-1, r.exit.to_numpy("i8")][prev + 1] >= time
    assert np.array_equal(result == -7, selected & busy)
    valid = (y[minute, 0] > 0) & (y[minute, 1] > 0)
    assert np.array_equal(result == -6, selected & ~busy & ~valid)
    ready = np.flatnonzero(selected & ~busy & valid)
    m = minute[ready]
    s = side[ready]
    h = y[m]
    limit = price_units(h[:, 0], s, increment)
    cash = np.r_[1000.0, r.after.to_numpy()][prev[ready] + 1]
    budget = np.minimum(cash * 0.25, h[:, 1] * 0.001)
    # Floating point close values can land exactly on a lot boundary.
    plan = np.floor(budget / (np.maximum(h[:, 0], limit * 0.0001) * STEP))
    floor = np.minimum(h[:, 0], limit * 0.0001) * plan * STEP
    small = (plan <= 0) | (floor + 1e-10 < h[:, 2]) | (limit <= 0)
    assert np.array_equal(result[ready] == -5, small)
    submitted = ready[~small]
    limit = limit[~small]
    s = s[~small]
    k = time[submitted]
    last = last_before(seconds, k + 2)
    accepted = np.full(len(k), config.relax) | ((last > 0) & (s * (last - limit) > 0))
    reason = result[submitted]
    np.testing.assert_array_equal(~accepted, (reason == -3) | (reason == -4))
    np.testing.assert_array_equal(reason == -4, (~accepted) & (last == 0))
    hit = penetration(seconds, k, s, limit, config.touch)
    np.testing.assert_array_equal(reason == -2, accepted & (hit == 57))
    # No condition on the size of future trading is allowed to affect submission.
    idx = accepted & (hit < 57)
    desired = plan[~small][idx]
    cap = np.floor(seconds[k[idx] + hit[idx], 4] * 0.01 / (limit[idx] * 0.0001 * STEP))
    expected = desired if config.full else np.minimum(desired, cap)
    np.testing.assert_array_equal(reason[idx], np.where(expected > 0, hit[idx], -1))
    execution = idx & (reason > 0)
    np.testing.assert_array_equal(r.lots, expected[expected > 0])
    np.testing.assert_array_equal(entries * 60, k[execution])
    np.testing.assert_array_equal(r.side, s[execution])
    np.testing.assert_array_equal(r.entry, k[execution] + hit[execution])
    assert len(r) == execution.sum()
    px = limit[execution]
    ts = f.second.to_numpy("i8")
    buy = f.why.eq(0).to_numpy()
    np.testing.assert_array_equal(f.loc[buy, "request"], k[execution] + 2)
    np.testing.assert_array_equal(f.loc[buy, "second"], k[execution] + hit[execution])
    rates = cost[ts // 60].copy()
    if config.maker >= 0:
        rates[buy] = config.maker
    cfg = Case(
        fee=rates, cost=np.where(buy, 0.0, config.cost), delay=hit[execution], cap=False
    )
    assert (
        np.abs(f.lots.to_numpy()[~buy]) * STEP * seconds[ts[~buy], 0] * 0.0001
        <= seconds[ts[~buy], 4] * 0.01 + 1e-6
    ).all()
    check = verify(
        d, r, f, cfg, _GridView(y, entries, px), _TradeView(seconds, ts, buy, px)
    )
    for code, field in [
        (-7, "overlap"),
        (-6, "stale"),
        (-5, "too_small"),
        (-1, "no_capacity"),
    ]:
        assert (result == code).sum() == d[field].sum()
    assert d.signals.sum() == selected.sum()
    assert d.attempts.sum() == selected.sum() - d.overlap.sum()
    assert d.no_tape.sum() == ((result >= -4) & (result <= -2)).sum()
    coverage = dict(
        submitted=len(k),
        last_stale=int((reason == -4).sum()),
        post_cross=int((reason == -3).sum()),
        rested=accepted.sum(),
        expired=int((reason == -2).sum()),
        first_penetration=idx.sum(),
        cancel_lag=int((reason >= 55).sum()),
        passive_turnover=(f.loc[buy, "lots"].abs() * STEP * f.loc[buy, "price"]).sum(),
    )
    return check, coverage


def replay(book, seconds, y, config, cost, start, stop, increment):
    nt = len(book.tickets)
    assert 0 <= start < stop <= len(y) // 1440 and y.shape == (len(seconds) // 60, 10)
    assert increment in (100, 1000)
    assert seconds.shape == (len(y) * 60, 5)
    assert cost.shape == (len(y),) and np.isfinite(cost).all() and (cost >= 0).all()
    assert book.tickets.shape == (nt, 7)
    assert book.long_close.ndim == book.short_close.ndim == 1
    assert (
        np.isfinite(book.tickets).all() and np.isin(book.tickets[:, 6], range(7)).all()
    )
    assert (np.diff(book.tickets[:, 0]) > 0).all() and (
        np.abs(book.tickets[:, 1]) == 1
    ).all()
    assert ((book.tickets[:, 0] >= 0) & (book.tickets[:, 0] < len(y))).all()
    assert config.maker in (0.0, 2.0, -1.0) and config.cost >= 0
    cap = max(32, 3 * nt)
    while True:
        days = np.zeros((stop - start, len(DAYS)))
        days[:, [4, 6]] = np.inf
        trades = np.zeros((nt, len(TRADES)))
        fills = np.empty((cap, len(FILLS)))
        used = np.zeros(2, dtype="i4")
        flags = np.full(nt, -9, dtype="i4")
        args = np.array(
            [
                start,
                stop,
                2,
                config.maker,
                config.cost,
                0,
                1,
                cap,
                nt,
                len(book.long_close),
                len(book.short_close),
                0,
                increment,
                config.relax,
                config.touch,
                config.full,
            ],
            dtype="f8",
        )
        vectors = (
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
            flags,
        )
        for a, k in zip(vectors, "diddiidddidi", strict=True):
            assert a.flags.c_contiguous and a.flags.aligned
            assert a.dtype == np.dtype("i4" if k == "i" else "f8")
        result = compiler()(*(a.ctypes.data for a in vectors))
        if result == -1 and cap < 5000000:
            cap *= 2
            continue
        if result:
            raise ValueError((result, start, stop, config))
        break
    d = pd.DataFrame(days, columns=DAYS, index=pd.RangeIndex(start, stop, name="day"))
    r = pd.DataFrame(trades[: used[0]].copy(), columns=TRADES)
    f = pd.DataFrame(fills[: used[1]].copy(), columns=FILLS)
    assert np.isfinite(days).all() and d.nav.gt(0.0).all()
    assert d.open.iloc[-1] == 0 and d.entries.sum() == d.exits.sum() == len(r)
    assert len(f) == len(r) + r.parts.sum()
    if len(r):
        assert np.all(r.exit > r.entry) and (r.exit < stop * DAY).all()
        assert np.all(r.minute.to_numpy()[1:] * 60 > r.exit.to_numpy()[:-1])
    check, summary = audit(book, seconds, y, config, cost, increment, flags, d, r, f)
    return d, r, f, check, summary, flags
