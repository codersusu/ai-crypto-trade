"""Inputs and decisions for the fully funded spot + short perp comparison.

All times are integer minutes since 2021-01-01. A bar on index i describes
[i,i+1). The earliest decision on its final value is i+1. Rates from
future settlements can debit/credit open risk but cannot trigger it.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
import numpy as np
import pandas as pd
from spot_markets import D0, D1, MINUTES, prices
from execution import floors
from bars import rates

LOT = 0.001
RULES = ("HBPERP", "HBDOC", "RATE30", "MONTH", "PRIOR", "QUARTER")
CASES = {
    # Minutes to submission, non-commission cost per side in bp, charges, spot exemption
    "standard": (1, 1, True, True),
    "frictionless": (1, 0, False, False),
    "stressed": (1, 5, True, True),
    "delay": (2, 1, True, True),
    "constant": (1, 1, True, False),
}


def offset(day):
    return (date.fromisoformat(day) - D0).days * 1440


A = offset("2024-01-01")
B = offset("2025-01-01")
PERIODS = {
    "early": (0, A),
    "validation": (A, B),
    "late": (B, MINUTES),
    "whole": (0, MINUTES),
}


def schedules():
    d = pd.date_range(D0, D1, freq="MS")
    starts = ((d - pd.Timestamp(D0)).days * 1440).to_numpy()
    months = dict(zip(starts[:-1] + 15, starts[1:] - 15))
    quarters = {
        m + 15: starts[min(i + 3, len(d) - 1)] - 15
        for i, m in enumerate(starts[:-1])
        if i % 3 == 0
    }
    return months, quarters


@dataclass
class Market:
    symbol: str
    spot: np.ndarray
    perp: np.ndarray
    mark: np.ndarray
    minimum: np.ndarray
    paid: np.ndarray
    rate: np.ndarray
    payment: np.ndarray
    valid: np.ndarray
    spot_mark: np.ndarray
    spot_low: np.ndarray
    futures_mark: np.ndarray
    futures_high: np.ndarray
    missing: np.ndarray


def marks(px, col):
    # For risk measurement only. Retain the prior close on a missing bar.
    c = pd.Series(px[:, 3]).ffill().to_numpy()
    return c, np.where(np.isfinite(px[:, col]), px[:, col], c)


def make(symbol, spot, perp, mark, minimum, paid, rate, payment):
    valid = (spot[:, 4] > 0) & (perp[:, 4] > 0)
    missing = ~(np.isfinite(spot[:, 3]) & np.isfinite(mark[:, 3]))
    sc, sl = marks(spot, 2)
    fc, fh = marks(mark, 1)
    return Market(
        symbol,
        spot,
        perp,
        mark,
        minimum,
        paid,
        rate,
        payment,
        valid,
        sc,
        sl,
        fc,
        fh,
        missing,
    )


def load(symbol):
    spot = prices(symbol)
    fut = prices(symbol, "m1")
    mark = prices(symbol, "mark1")
    fees = rates(symbol, mark)
    t = (fees.sec // 60).to_numpy(dtype=np.int64)
    assert np.array_equal(t, np.arange(0, MINUTES, 480))
    rates_arr = fees.rate.to_numpy()
    return make(
        symbol,
        spot,
        fut,
        mark,
        floors(symbol, MINUTES // 1440),
        t,
        rates_arr,
        rates_arr * fees.px.to_numpy(),
    )


def old_rate(m, times, n):
    # A payment in minute i may arrive late within the minute. Require
    # five whole minutes after the END of the payment minute.
    idx = m.paid.searchsorted(times - 6, side="right")
    z = np.full(len(idx), np.nan)
    ok = idx >= n
    prefix = np.r_[0.0, m.rate.cumsum()]
    z[ok] = (prefix[idx[ok]] - prefix[idx[ok] - n]) / n
    return z


def decision_map(m):
    # For a signal at t the latest reference minute is t-1.
    s = m.spot[:, 3]
    f = m.perp[:, 3]
    ent = np.flatnonzero(m.valid & (f >= s * 1.01)) + 1
    closing = np.flatnonzero(m.valid & (s >= f * 0.999)) + 1
    narrow = np.flatnonzero(m.valid & (s >= f * 1.001)) + 1
    pay = np.arange(480, len(s), 480) - 15
    event = pay[old_rate(m, pay, 1) >= 0.0034 - 1e-14]
    months, quarters = schedules()
    month = np.asarray(list(months), dtype=int)
    prior = month[old_rate(m, month, 21) * 90 > 0.0034 + 1e-14]
    return {
        "HBPERP": (ent, closing),
        "HBDOC": (ent, narrow),
        "RATE30": (event, {}),
        "MONTH": (month, months),
        "PRIOR": (prior, months),
        "QUARTER": (np.array(list(quarters), dtype=int), quarters),
    }


def expiry(rule, decision, entry, exit_info, delay, end):
    if rule.startswith("HB"):
        idx = int(exit_info.searchsorted(entry + 1))
        t = decision + 240
        if idx < len(exit_info):
            t = min(t, int(exit_info[idx]))
    elif rule == "RATE30":
        t = decision + 30
    else:
        t = exit_info[decision]
    return min(t + delay, end - 10)
