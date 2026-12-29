"""Use second-resolution entry decisions and indicator exits in dated replay.

Limit and stop price is never assigned as an actual execution. Timing rules
differ only in the opening order clock and in observing indicator exits.
"""

from __future__ import annotations

import ctypes as ct
from dataclasses import replace
import functools
import hashlib
import subprocess as sp
import numpy as np
import pandas as pd
from execution import DAY, DAYS, TRADES, FILLS
from ledger import verify
from levels import CLOSE, CUTOFF
from promo_model import translation
from quotes import CACHE


def source():
    code = translation()
    for old, new in [
        ("ptr + n, after / 60", "ptr + n, after"),
        ("INF : *i * 60;", "INF : *i;"),
        ("I minute = I(o.minute);", "I minute = I(o.minute) / 60;"),
        ("I decision = minute * 60;", "I decision = I(o.minute);"),
        (
            "I entry = decision + delay;",
            "I entry = (args[12] ? (decision+59)/60*60 : decision) + delay;",
        ),
    ]:
        if code.count(old) != 1:
            raise RuntimeError(f"review simulator at {old}")
        code = code.replace(old, new)
    return code.encode()


@functools.lru_cache(maxsize=1)
def compiler():
    data = source()
    CACHE.mkdir(exist_ok=True, parents=True)
    lib = CACHE / f"level_{hashlib.sha256(data).hexdigest()[:16]}.so"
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
    fn.argtypes = [ct.c_void_p] * 11
    fn.restype = ct.c_int
    return fn


def replay(events, seconds, y, config, cost, start, stop, *, defer=False):
    a = events.orders
    z = events.flatten
    n = len(a)
    assert 0 <= start < stop <= len(y) // 1440 and y.shape == (len(seconds) // 60, 10)
    assert seconds.shape == (len(y) * 60, 5)
    assert cost.shape == (len(y),) and np.isfinite(cost).all() and (cost >= 0).all()
    assert (
        a.shape == (n, 7) and np.isfinite(a).all() and np.isin(a[:, 1], [-1, 1]).all()
    )
    assert a[:, 3:].sum() == 0 and np.abs(a[:, 3:]).sum() == 0
    assert (a[:, 0] == np.floor(a[:, 0])).all()
    signal = a[:, 0].astype("i8")
    assert (
        (signal % DAY >= 60)
        & (signal % DAY < CUTOFF)
        & (signal >= 0)
        & (signal < len(seconds))
    ).all()
    assert (np.diff(signal // DAY) > 0).all()
    assert np.isin(signal // DAY * DAY + CLOSE, z).all()
    assert z.ndim == 1 and (np.diff(z) > 0).all()
    assert config.delay in (2, 10, 120) and config.cap
    cap = max(32, 3 * n)
    while True:
        days = np.zeros((stop - start, len(DAYS)))
        days[:, [4, 6]] = np.inf
        trades = np.zeros((n, len(TRADES)))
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
                1,
                cap,
                n,
                len(z),
                len(z),
                0,
                defer,
            ],
            dtype="f8",
        )
        arrays = (args, seconds, y, a, z, z, days, trades, fills, used, cost)
        for block, k in zip(arrays, "diddiidddid", strict=True):
            assert block.flags.c_contiguous and block.flags.aligned
            assert block.dtype == np.dtype("i4" if k == "i" else "f8")
        result = compiler()(*(block.ctypes.data for block in arrays))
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
    assert int(d.signals.sum()) == int(
        ((signal >= start * DAY) & (signal < stop * DAY)).sum()
    )
    ix = (signal // DAY).searchsorted(r.entry.to_numpy("i8") // DAY)
    requested = signal[ix]
    arrival = (60 * ((requested + 59) // 60) if defer else requested) + config.delay
    np.testing.assert_array_equal(r.side, a[ix, 1])
    np.testing.assert_array_equal(r.entry, arrival)
    np.testing.assert_array_equal(r.minute, requested // 60)
    if len(r):
        exit_clock = z[z.searchsorted(arrival, side="right")] + config.delay
        assert np.all(r.exit > r.entry) and (r.exit < stop * DAY).all()
        assert (r.close_request <= exit_clock).all()
        assert (r.close_request <= r.entry + 14400).all()
        assert np.all(requested[1:] > r.exit.to_numpy()[:-1])
    cfg = replace(
        config,
        fee=cost[f.second.to_numpy("i8") // 60],
        delay=arrival - requested // 60 * 60,
    )
    check = verify(d, r, f, cfg, y, seconds)
    r["decision"] = requested
    return d, r, f, check
