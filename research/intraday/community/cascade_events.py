"""Causal liquidation pressure signals and a freely visible price control."""

from __future__ import annotations

import numpy as np
import pandas as pd

from cascade_data import MAJORS, START, END
from recipes import Signals


def episodic(bucket, pressure, threshold, lookback):
    """First exceedance after *no* previous exceedance for lookback bars."""
    time = np.asarray(bucket, dtype=int)
    pressure = np.asarray(pressure, dtype=float)
    assert (np.diff(time) > 0).all()
    active = (np.abs(pressure) >= threshold) & np.isfinite(pressure) & (pressure != 0)
    when = time[active]
    take = (np.diff(when, prepend=-(10**10)) > lookback) & (when >= lookback)
    return when[take] + 1, np.sign(pressure[active][take]).astype("i1")


def pressure_signals(rows, coin):
    subset = rows[rows.coin.eq(coin)].sort_values("minute")
    assert coin in MAJORS
    minute = subset.minute.to_numpy(dtype=int) - START * 1440
    assert (minute >= 0).all()
    i, s = episodic(minute, subset.cash.to_numpy(), 1_000_000, 60)
    valid = i < (END - START) * 1440
    return i[valid] + START * 1440, s[valid]


def prior_threshold(x, begin, stop, days=28):
    """One threshold for all bars in a UTC day, shifted before any use."""
    assert days <= begin < stop and len(x) >= stop * 1440
    body = x[:, 3] / x[:, 0] - 1.0
    body[(x[:, 4] <= 0.0) | ~np.isfinite(x[:, 4])] = np.nan
    cut = np.empty(stop - begin)
    for i, d in enumerate(range(begin, stop)):
        history = body[(d - days) * 1440 : d * 1440]
        cut[i] = np.nanquantile(np.abs(history), 0.999)
    assert np.isfinite(cut).all()
    return body[begin * 1440 : stop * 1440].copy(), cut


def price_signals(x):
    body, cut = prior_threshold(x, START, END)
    large = np.abs(body) > np.repeat(cut, 1440)
    i = np.flatnonzero(large)
    when, s = episodic(i, -body[i], 0, 60)
    keep = when < (END - START) * 1440
    return when[keep] + START * 1440, s[keep]


def book(events, reverse, minutes, length):
    assert minutes in (15, 60, 240)
    i, s = events
    assert ((i >= 0) & (i < length)).all()
    assert (np.diff(i) > 60).all()
    values = np.zeros((len(i), 7))
    values[:, 0] = i
    values[:, 1] = s if reverse else -s
    # When a signal is skipped its time exit must not close another trade.
    # Gaps exceed 60 minutes. The 240-minute case uses the engine's own cap.
    exits = np.asarray(i + minutes if minutes < 240 else [], dtype="i4")
    exits = exits[exits < length]
    return Signals(values, exits, exits.copy())


def alt_triggers(frame):
    # Reject scaled or non-uppercase products rather than mapping aliases.
    base = frame.loc[~frame.coin.isin(MAJORS)].copy()
    native = base.coin.str.fullmatch(r"[A-Z][A-Z0-9]{1,14}")
    base["unit_ok"] = native & ~base.coin.str.startswith(
        ("KPEPE", "KBONK", "KSHIB", "KFLOKI")
    )
    base["slot"] = base.minute // 15 - START * 96
    grouped = (
        base.groupby(["coin", "unit_ok", "slot"], observed=True)
        .cash.sum()
        .reset_index()
    )
    output = []
    for (coin, ok), g in grouped.groupby(["coin", "unit_ok"], sort=True):
        i, s = episodic(g.slot.to_numpy(), g.cash.to_numpy(), 250000, 4)
        if len(i):
            output.append(
                pd.DataFrame(dict(symbol=coin, unit_ok=ok, slot=i + START * 96, side=s))
            )
    return pd.concat(output, ignore_index=True)
