"""Causal first daily signals for the three archived Chinese community rules.

Prices are in units of 1e-4. Fractions in the boundary tests are handled by
integer cross-multiplication. No price from after the event defines a level.
"""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from execution import DAY

RULES = ("DUAL_VN", "DUAL_FMZ", "RB_FMZ")
CLOSE = 23 * 3600 + 55 * 60
CUTOFF = 23 * 3600 + 50 * 60


@dataclass
class Events:
    orders: np.ndarray
    flatten: np.ndarray


def reference(x):
    """x has four prior days plus the evaluation history, in UTC minutes."""
    assert len(x) % 1440 == 0 and len(x) > 4 * 1440
    v = x.reshape(-1, 1440, x.shape[1])
    active = np.isfinite(v[:, :, :5]).all(axis=-1) & (v[:, :, :5] > 0).all(axis=-1)
    high = np.max(np.where(active, v[:, :, 1], -np.inf), axis=1)
    low = np.min(np.where(active, v[:, :, 2], np.inf), axis=1)
    ix = 1439 - np.argmax(active[:, ::-1], axis=1)
    close = v[np.arange(len(v)), ix, 3]
    result = []
    for j in range(4, len(v)):
        # Day j is viewed only through its opening minute.
        if not active[j, 0] or not active[j - 4 : j].any(axis=1).all():
            result.append(None)
            continue
        take = slice(j - 4, j)
        raw = np.array(
            [
                v[j, 0, 0],
                high[j - 1],
                low[j - 1],
                close[j - 1],
                high[take].max(),
                low[take].min(),
                close[take].max(),
                close[take].min(),
            ]
        )
        o, h, prev_low, c, hh, ll, hc, lc = (int(a) for a in np.rint(raw * 10000))
        assert o > 0 and h >= c >= prev_low > 0 and hh >= hc >= lc >= ll > 0
        result.append((o, h, prev_low, c, max(hh - lc, hc - ll)))
    return result


def view(b, minutes):
    """An empty minute does not issue a decision on an old price."""
    assert 60 <= len(b) <= DAY and b.shape[1] == 5
    ok = b[:, 3] > 0
    if minutes:
        n = len(b) // 60
        j = np.arange(1, n * 60 + 1, dtype="i4")
        z = np.where(ok[: len(j)], j, 0).reshape(n, 60).max(axis=1)
        keep = z > 0
        idx = z[keep] - 1
        time = ((np.nonzero(keep)[0] + 1) * 60).astype("i4")
    else:
        idx = np.flatnonzero(ok)
        time = (idx + 1).astype("i4")
    price = b[idx, 3].astype("i8")
    high = np.maximum.accumulate(b[:, 1])[idx].astype("i8")
    low = np.minimum.accumulate(np.where(ok, b[:, 2], np.iinfo("i4").max))[idx].astype(
        "i8"
    )
    return time, price, high, low


def first(ok):
    return int(np.argmax(ok)) if ok.any() else None


def intraday(b, prior, minutes=False):
    """One signal for each rule at most. Time denotes a closed interval end."""
    out = {}
    if prior is None:
        return out
    o, h, prev_low, c, rng = prior
    time, p, high, low = view(b, minutes)
    active = (time >= 60) & (time < CUTOFF)
    delta = p - o
    normal = np.array([CLOSE], dtype="i4")
    for key, mult, hi, lo in [
        (RULES[0], 5, 2 * (h - prev_low), 3 * (h - prev_low)),
        (RULES[1], 2, rng, rng),
    ]:
        if min(hi, lo) <= 0:
            continue
        positive = delta * mult >= hi
        negative = delta * mult <= -lo
        i = first(active & (positive | negative))
        if i is not None:
            side = 1 if positive[i] else -1
            stop = o + (-lo if side == 1 else hi) / mult
            out[key] = (int(time[i]), side, max(stop, 0.0) / 1e4, normal)

    # The 2016 script uses "below S1" for its dip buy. Its spot sale is
    # a flatten, not an instruction to initiate a short.
    if h > prev_low:
        total = h + prev_low + c
        r1, r2, r3 = (
            2 * total - 3 * prev_low,
            total + 3 * (h - prev_low),
            3 * h + 2 * (total - 3 * prev_low),
        )
        s1, s2, s3 = (
            2 * total - 3 * h,
            total - 3 * (h - prev_low),
            3 * prev_low - 2 * (3 * h - total),
        )
        highest, lowest, current = 3 * high, 3 * low, 3 * p
        sell = (current < s3) | ((highest > r2) & (highest < r3) & (current < r1))
        buy = (current > r3) | ((lowest < s2) & (lowest > s3) & (current < s1))
        i = first(active & buy & ~sell)
        if i is not None:
            t = int(time[i])
            exits = np.r_[time[(time > t) & (time < CLOSE) & sell], normal]
            out[RULES[2]] = (t, 1, max(0.0, s3 / 3e4), exits)
    return out


def evaluate(seconds, bars):
    assert len(seconds) % DAY == 0 and seconds.shape[1] == 5
    n = len(seconds) // DAY
    refs = reference(bars)
    assert len(refs) == n
    lists = {(key, clock): ([], []) for clock in ("second", "minute") for key in RULES}
    coverage = []
    for j, prior in enumerate(refs):
        start = j * DAY
        b = seconds[start : start + DAY]
        row = dict(
            day=j, available=int(prior is not None), traded=int((b[:, 0] > 0).sum())
        )
        for clock in ("second", "minute"):
            outcomes = intraday(b, prior, clock == "minute")
            for key in RULES:
                if key not in outcomes:
                    row[key + "_" + clock] = 0
                    continue
                t, sign, stop, exits = outcomes[key]
                orders, flags = lists[key, clock]
                orders.append([start + t, sign, stop, 0.0, 0.0, 0.0, 0.0])
                flags.append((exits + start).astype("i4"))
                row[key + "_" + clock] = sign * t
        coverage.append(row)
    result = {}
    for k, (orders, flags) in lists.items():
        a = np.array(orders, dtype="f8").reshape(-1, 7)
        z = np.concatenate(flags) if flags else np.array([], dtype="i4")
        assert (np.diff(z) > 0).all() and (np.diff(a[:, 0]) > 0).all()
        result[k] = Events(a, z)
    return result, coverage
