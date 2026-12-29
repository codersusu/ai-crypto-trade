"""Causal signal generators. Every emitted minute is a CLOSED interval's end.

This module never sees fills or account outcomes. Levels of zero mean no
corresponding order. Static stops and targets are prices, distance and R
are resolved from actual fills. A secondary clock of exits is separate.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
import numpy as np
import pandas as pd
import exchange_calendars as xc

from bars import ema, ema3, collapse, prev_cross
from public_data import D0, WARM

SOURCE_DATES = {
    "OPEN_PUSH": "2023-05-15",
    "OPEN_RETEST": "2023-05-15",
    "RECLAIM": "2023-05-04",
    "VALUE": "2023-07-27",
    "SPIKE": "2025-09-27",
    "VW_TREND": "2026-09-23",
    "VW_FADE": "2026-09-23",
    "EMA3": "2026-07-08",
    "HA1": "2026-07-06",
    "HA5": "2026-07-06",
    "NY_ORB": "2025-04-22",
    "MACD15": "2024-08-04",
    "MACD30": "2025-11-06",
    "ST30": "2025-11-28",
    "STM15": "2024-08-04",
    "RAY_BB": "2023-07-31",
    "RSI2": "2024-03-21",
    "SCALP": "2026-12-05",
    "BB60": "2025-04-22",
    "SQUEEZE": "2014-09-29",
    "UT15": "2026-12-04",
}
assert len(SOURCE_DATES) == 21
W = (D0 - WARM).days * 1440
N_COLS = 7


@dataclass
class Signals:
    tickets: np.ndarray
    long_close: np.ndarray
    short_close: np.ndarray

    def prefix(self, stop):
        return Signals(
            self.tickets[self.tickets[:, 0] < stop],
            self.long_close[self.long_close < stop],
            self.short_close[self.short_close < stop],
        )


def emit(
    bars,
    tf,
    long=False,
    short=False,
    *,
    sl=0,
    ss=0,
    tl=0,
    ts=0,
    distance=0,
    rr=0,
    close_l=False,
    close_s=False,
    kind=0,
    first=False,
    offset=W,
):
    n = len(bars)
    time = (np.arange(n) + 1) * tf - offset
    seen = (bars.volume.to_numpy() > 0) & (time >= 0) & (time < n * tf - offset)
    buy = seen & np.asarray(long)
    sell = seen & np.asarray(short)
    ix = np.flatnonzero(buy ^ sell)
    direction = np.where(buy[ix], 1, -1)

    def take(v):
        return np.broadcast_to(np.asarray(v), n)[ix]

    z = np.zeros((len(ix), N_COLS))
    z[:, 0], z[:, 1] = time[ix], direction
    z[:, 2] = np.where(direction == 1, take(sl), take(ss))
    z[:, 3] = np.where(direction == 1, take(tl), take(ts))
    z[:, 4], z[:, 5], z[:, 6] = take(distance), rr, kind
    z = z[np.isfinite(z).all(1) & (z[:, 2:6] >= 0).all(1)]
    if first and len(z):
        z = z[np.r_[True, np.diff(z[:, 0] // 1440) != 0]]

    def exits(values):
        return np.ascontiguousarray(time[seen & np.asarray(values)], dtype=np.int32)

    return Signals(np.ascontiguousarray(z), exits(close_l), exits(close_s))


def crossed(a, b, up=True):
    return prev_cross(a, b, up)


def smoothed(a, n):
    return (
        a.ewm(alpha=1 / n, min_periods=n, adjust=False, ignore_na=True)
        .mean()
        .where(a.notna())
    )


def strength(c, n):
    change = c.diff()
    gains = smoothed(change.clip(lower=0), n)
    losses = smoothed((-change).clip(lower=0), n)
    total = gains + losses
    return (100 * gains / total).mask(total == 0, 0.0)


def true_range(bars):
    p = bars.close.shift(1)
    return pd.Series(
        np.maximum(bars.high.to_numpy(), p.to_numpy())
        - np.minimum(bars.low.to_numpy(), p.to_numpy())
    )


def trend_strength(b):
    pos, neg = b.high.diff(), -b.low.diff()
    p = smoothed(
        pos.where((pos > neg) & (pos > 0), 0.0).where(pos.notna() & neg.notna()), 14
    )
    n = smoothed(
        neg.where((neg > pos) & (neg > 0), 0.0).where(pos.notna() & neg.notna()), 14
    )
    dx = 100 * (p - n).abs() / (p + n)
    return smoothed(dx.mask((p + n) == 0, 0.0), 14)


def supertrend(b):
    mid = (b.high + b.low) * 0.5
    width = smoothed(true_range(b), 10) * 3
    stop = np.full(len(b), np.nan)
    direction = np.zeros(len(b), dtype=np.int8)
    prev = np.nan
    top = low = np.nan
    up = False
    for i, (p, u, d) in enumerate(
        zip(b.close.to_numpy(), (mid + width).to_numpy(), (mid - width).to_numpy())
    ):
        if not (p > 0 and u > 0 and d > 0):
            continue
        if not np.isfinite(prev):
            top, low = u, d
        else:
            top = u if u < top or prev > top else top
            low = d if d > low or prev < low else low
            up = (p >= low) if up else (p > top)
        stop[i] = low if up else top
        direction[i] = 1 if up else -1
        prev = p
    return pd.Series(direction), pd.Series(stop)


def utline(c, atr):
    line = np.full(len(c), np.nan)
    prev = np.nan
    old = 0.0
    for i, (p, v) in enumerate(zip(c.to_numpy(), atr.to_numpy())):
        if not (p > 0 and v > 0):
            continue
        if not np.isfinite(prev):
            line[i] = old
        elif p > old and prev > old:
            line[i] = max(old, p - v)
        elif p < old and prev < old:
            line[i] = min(old, p + v)
        else:
            line[i] = p - v if p > old else p + v
        old, prev = line[i], p
    return pd.Series(line)


def pullback(b, tick, n=5):
    return b.low.rolling(n).min() - tick, b.high.rolling(n).max() + tick


def slower_at_close(s, factor):
    # The final fast candle of each slow interval can use that slow close.
    j = np.arange(1, len(s) * factor + 1) // factor
    return pd.Series(np.r_[np.nan, s.to_numpy()][j])


def ha(b, tf, tick, h4):
    c = (b.open + b.high + b.low + b.close) * 0.25
    prev = c.shift().copy()
    prev.iloc[0] = (b.open.iloc[0] + b.close.iloc[0]) * 0.5
    o = prev.ewm(alpha=0.5, adjust=False, ignore_na=True).mean().where(prev.notna())
    r = strength(c, 14)
    m = ema(c, 9)
    f = slower_at_close(h4, 240 // tf)
    low = crossed(r, 32, False)
    high = crossed(r, 64)
    long = (
        (low.shift(1, fill_value=False) | low.shift(2, fill_value=False))
        & (c > o)
        & (c > m)
        & (b.close > f)
    )
    short = (
        (high.shift(1, fill_value=False) | high.shift(2, fill_value=False))
        & (c < o)
        & (c < m)
        & (b.close < f)
    )
    sl, ss = pullback(b, tick)
    return emit(b, tf, long, short, sl=sl, ss=ss, rr=2.0, kind=1)


def scalp(b):
    lo = b.low.rolling(5).min()
    span = b.high.rolling(5).max() - lo
    k = (100 * (b.close - lo) / span).mask(span == 0, 0.0)
    d = k.rolling(3).mean()
    long = (
        (b.open < ema(b.low, 5))
        & (trend_strength(b) > 30)
        & (k < 30)
        & (d < 30)
        & crossed(k, d)
    )
    exit_ = (b.open >= ema(b.high, 5)) | crossed(k, 70) | crossed(d, 70)
    return emit(b, 1, long & ~exit_, close_l=exit_, kind=2)


def band(b, n):
    mean = b.close.rolling(n).mean()
    width = 2 * b.close.rolling(n).std(ddof=0)
    return mean, mean - width, mean + width


def squeeze(b):
    m, lo, hi = band(b, 20)
    w = 1.5 * true_range(b).rolling(20).mean()
    on = (lo > m - w) & (hi < m + w)
    off = (lo < m - w) & (hi > m + w)
    d = b.close - ((b.high.rolling(20).max() + b.low.rolling(20).min()) * 0.5 + m) * 0.5
    # Fitted value at the right edge of a rolling least-squares line.
    u = np.arange(20) - 9.5
    weights = 0.05 + u * 9.5 / (u @ u)
    val = pd.Series(
        np.r_[np.full(19, np.nan), np.convolve(d, weights[::-1], mode="valid")]
    )
    release = on.shift(1, fill_value=False) & off
    return emit(
        b,
        15,
        release & (val > 0),
        release & (val < 0),
        close_l=val.diff() < 0,
        close_s=val.diff() > 0,
    )


def indicators(out, x, tick):
    b = collapse(x, 180)
    buy, sell = ema3(b)
    out["EMA3"] = emit(b, 180, buy, close_l=sell)
    h4 = ema(collapse(x, 240).close, 50)
    for tf in [5, 1]:
        b = collapse(x, tf)
        out[f"HA{tf}"] = ha(b, tf, tick, h4)
    out["SCALP"] = scalp(b)
    b = collapse(x, 60)
    m, lo, _ = band(b, 30)
    out["BB60"] = emit(
        b,
        60,
        (b.close < lo) & (strength(b.close, 13) < 30),
        distance=2 * smoothed(true_range(b), 14),
        tl=m,
    )
    for tf in [15, 30]:
        b = collapse(x, tf)
        c = b.close
        sl, ss = pullback(b, tick)
        macd = ema(c, 12) - ema(c, 26)
        fast = ema(macd, 9)
        slow = ema(c, 200)
        up = crossed(macd, fast) & (c > slow)
        dn = crossed(macd, fast, False) & (c < slow)
        direction, trail = supertrend(b)
        if tf == 30:
            day = collapse(x, 1440).close
            # At the midnight boundary the just completed day is known.
            above = slower_at_close(day - ema(day, 9), 48) > 0
            out["MACD30"] = emit(b, 30, up & (macd < 0) & above, sl=sl, rr=1.5)
            out["ST30"] = emit(
                b,
                30,
                (direction == 1) & (direction.shift() == -1) & (c > slow),
                (direction == -1) & (direction.shift() == 1) & (c < slow),
                sl=trail - tick,
                ss=trail + tick,
                rr=1.5,
            )
            continue
        out["MACD15"] = emit(
            b, 15, up & (macd < 0), dn & (macd > 0), sl=sl, ss=ss, rr=1.5
        )
        out["STM15"] = emit(
            b, 15, up & (direction == 1), dn & (direction == -1), sl=sl, ss=ss, rr=1.5
        )
        m5, m200 = c.rolling(5).mean(), c.rolling(200).mean()
        r = strength(c, 2)
        out["RSI2"] = emit(
            b,
            15,
            (c > m200) & (r <= 10),
            (c < m200) & (r >= 90),
            close_l=c > m5,
            close_s=c < m5,
        )
        m, lo, hi = band(b, 20)
        p = c.shift()
        o = b.open
        po = o.shift()
        buy = (
            (p < po)
            & (p < lo.shift())
            & (b.low.shift() <= b.low.shift(2).rolling(20).min())
            & (o <= p)
            & (c >= po)
        )
        sell = (
            (p > po)
            & (p > hi.shift())
            & (b.high.shift() >= b.high.shift(2).rolling(20).max())
            & (o >= p)
            & (c <= po)
        )
        sl2, ss2 = pullback(b, tick, 2)
        out["RAY_BB"] = emit(b, 15, buy, sell, sl=sl2, ss=ss2, tl=m, ts=m)
        out["SQUEEZE"] = squeeze(b)
        line = utline(c, smoothed(true_range(b), 10))
        buy, sell = crossed(c, line), crossed(c, line, False)
        out["UT15"] = emit(b, 15, buy, sell, close_l=sell, close_s=buy)


def new_york(b):
    cal = xc.get_calendar("XNYS", start=str(WARM), end="2026-12-31")
    op = cal.schedule.open
    # t = 10:00,...,11:45 local. Convert the NYSE open to a UTC grid
    # before indexing, so DST transitions are not hard coded.
    minutes = (
        op.array.asi8 * (pd.Timedelta(1, unit=op.dt.unit).value)
        - pd.Timestamp(WARM).value
    ) // 60_000_000_000
    assert (minutes % 15 == 0).all()
    starts = minutes // 15
    cond = np.zeros(len(b), dtype=bool)
    stop = np.zeros(len(b), dtype=float)
    o, h, lw, c = (b[col].to_numpy() for col in ("open", "high", "low", "close"))
    for d in range(1, 9):
        j = starts[(starts >= 0) & (starts + d < len(b))]
        k = j + d
        cond[k] = (o[k] <= h[j]) & (c[k] > h[j]) & (lw[j] > 0)
        stop[k] = lw[j]
    return emit(b, 15, cond, sl=stop, rr=1.5)


def daily_open(out, x, interest, tick):
    b = collapse(x, 5)
    o, h, lw, c, v = b.open, b.high, b.low, b.close, b.volume
    intraday = (np.arange(len(c)) % 288 + 1) * 5
    hours = (intraday >= 20) & (intraday <= 60)
    start = pd.Series(np.repeat(o.to_numpy()[::288], 288))
    first_h = np.repeat(h.to_numpy().reshape(-1, 288)[:, :3].max(1), 288)
    first_l = np.repeat(lw.to_numpy().reshape(-1, 288)[:, :3].min(1), 288)
    grid = np.arange(1, len(c) + 1) - W // 5
    ok = (grid >= 6) & (grid <= len(interest))
    rising = np.zeros(len(c), bool)
    rising[ok] = interest[grid[ok] - 3] > interest[grid[ok] - 6]
    active = hours & rising & (v > v.shift().rolling(20).median() * 1.5)
    push = active & (c > start) & (c > first_h) & (c.shift() <= first_h)
    fall = active & (c < start) & (c < first_l) & (c.shift() >= first_l)
    out["OPEN_PUSH"] = emit(b, 5, push, fall, sl=lw - tick, ss=h + tick, rr=1.5)
    support = (
        hours
        & (c.shift() > start)
        & (c.shift(2) > start)
        & (lw <= start)
        & (c > o)
        & (c > start)
    )
    reject = (
        hours
        & (c.shift() < start)
        & (c.shift(2) < start)
        & (h >= start)
        & (c < o)
        & (c < start)
    )
    out["OPEN_RETEST"] = emit(
        b, 5, support, reject, sl=lw - tick, ss=h + tick, rr=1.5, first=True
    )


def extremes(out, x, tick):
    b = collapse(x, 15)
    out["NY_ORB"] = new_york(b)

    def lag(s):
        return s.shift(2).rolling(20)

    high = lag(b.high).max()
    low = lag(b.low).min()
    spike = b.volume.shift() > 3 * lag(b.volume).median()
    up = (
        spike
        & (b.low.shift() < low)
        & (b.low >= b.low.shift())
        & (b.close > low)
        & (b.close > b.open)
    )
    down = (
        spike
        & (b.high.shift() > high)
        & (b.high <= b.high.shift())
        & (b.close < high)
        & (b.close < b.open)
    )
    sl, ss = pullback(b, tick, 2)
    mid = (high + low) * 0.5
    out["SPIKE"] = emit(b, 15, up, down, sl=sl, ss=ss, tl=mid, ts=mid)
    # At the start of each small candle only its PREVIOUS 15m group is known.
    support = np.repeat(b.low.shift().rolling(4).min().to_numpy(), 15)
    p = collapse(x, 1)
    sell = p.volume - p.buy
    flush = (p.low < support) & (sell > sell.shift().rolling(59).max())
    back = (
        flush.shift(fill_value=False)
        & (p.close > np.r_[np.nan, support[:-1]])
        & (p.close > p.open)
        & (p.volume < p.volume.shift())
    )
    out["RECLAIM"] = emit(p, 1, back, sl=p.low.rolling(2).min() - tick, rr=1.5)


def area(levels, low, high):
    if not (np.isfinite(levels).all() and high > low > 0 and levels.sum() > 0):
        return np.nan, np.nan
    a = b = peak = int(levels.argmax())
    total = levels[peak]
    threshold = 0.7 * levels.sum()
    while a > 0 or b < len(levels) - 1:
        left = levels[a - 1] if a else -1
        right = levels[b + 1] if b < len(levels) - 1 else -1
        take_right = right > left or (left == right and b - peak <= peak - a)
        more = right if take_right else left
        if total + more > threshold:
            break
        total += more
        if take_right:
            b += 1
        else:
            a -= 1
    step = (high - low) / len(levels)
    return low + step * a, low + step * (b + 1)


def rotation(out, x, profile, tick):
    # Profile d is only visible on d+1, never within d itself.
    b = collapse(x[W:], 30)
    days = collapse(x[W:], 1440)
    ranged = (days.open - days.close).abs() <= (days.high - days.low) / 3
    ranged = np.repeat(ranged.shift(fill_value=False).to_numpy(), 48)
    first = np.repeat(days.open.to_numpy(), 48)
    y = np.vstack((np.full((1, 2), np.nan), profile[:-1]))
    lo = np.repeat(y[:, 0], 48)
    hi = np.repeat(y[:, 1], 48)
    inside = (
        (b.close >= lo)
        & (b.close <= hi)
        & (b.close.shift() >= lo)
        & (b.close.shift() <= hi)
    )
    setup = (
        ranged & inside & (np.arange(len(b)) % 48 >= 1) & (np.arange(len(b)) % 48 < 47)
    )
    sl, ss = pullback(b, tick, 2)
    out["VALUE"] = emit(
        b,
        30,
        setup & (first < lo),
        setup & (first > hi),
        sl=sl,
        ss=ss,
        tl=hi,
        ts=lo,
        first=True,
        offset=0,
    )


def anchored(out, x, moments):
    b = collapse(x[W:], 15)
    c = b.close
    # Do not backfill a delayed or missing minute from a following print.
    sums = moments.reshape(-1, 96, 15, 3).sum(2).cumsum(axis=1).reshape(-1, 3)
    v, q, m2 = sums.T
    with np.errstate(divide="ignore", invalid="ignore"):
        mean = pd.Series(q / v)
        sigma = pd.Series(np.sqrt(np.maximum(m2 / v - mean.to_numpy() ** 2, 0.0)))
    band = sigma / mean
    prior = (
        pd.DataFrame(band.to_numpy().reshape(-1, 96))
        .shift(1)
        .rolling(20)
        .median()
        .to_numpy()
        .ravel()
    )
    slope = mean.diff(4)
    slot = np.arange(len(c)) % 96 + 1
    ready = (slot >= 8) & (slot < 96) & (sigma > 0)
    upper = mean + sigma
    lower = mean - sigma
    follow = ready & (band > prior)
    fade = ready & (band < prior) & (slope.abs() < 0.1 * sigma)
    out["VW_TREND"] = emit(
        b,
        15,
        follow & crossed(c, upper) & (slope > 0.25 * sigma),
        follow & crossed(c, lower, False) & (slope < -0.25 * sigma),
        sl=mean,
        ss=mean,
        rr=1.5,
        offset=0,
    )
    out["VW_FADE"] = emit(
        b,
        15,
        fade & crossed(c, lower),
        fade & crossed(c, upper, False),
        sl=mean - 2 * sigma,
        ss=mean + 2 * sigma,
        tl=mean,
        ts=mean,
        offset=0,
    )


def all_signals(s, x, interest, moments, profile):
    n = len(x) - W
    assert n > 0 and n % 1440 == 0 and len(interest) == n // 5
    assert moments.shape == (n, 3) and profile.shape == (n // 1440, 2)
    tick = {"BTCUSDT": 0.30, "ETHUSDT": 0.03}[s]
    out = {}
    indicators(out, x, tick)
    daily_open(out, x, interest, tick)
    extremes(out, x, tick)
    rotation(out, x, profile, tick)
    anchored(out, x, moments)
    assert set(out) == set(SOURCE_DATES)
    out["CLOCK"] = emit(collapse(x, 1440), 1440, True)
    out["HOLD"] = out["CLOCK"]
    for row in out.values():
        assert (np.diff(row.tickets[:, 0]) > 0).all()
        assert (row.tickets[:, 0] >= 0).all() and (row.tickets[:, 0] < n).all()
    return out


def published(rule):
    d = date.fromisoformat(SOURCE_DATES[rule]) + date.resolution
    return max(0, (d - D0).days)
