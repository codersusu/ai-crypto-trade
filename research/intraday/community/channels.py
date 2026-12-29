"""Independent implementations of the additional public TradingView/video rules.

These are deliberately not imported by the locked first 21 strategies.
Custom exit flags are consumed by the supplemental replay only.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from bars import collapse, ema
from recipes import W, crossed, smoothed, strength, true_range, emit

DATES = dict(
    JOEL="2022-02-14",
    JOEL_LIVE="2022-02-14",
    ICHIMOKU="2021-03-25",
    TRIPLE="2021-05-05",
    PIVOT_VW="2021-06-10",
    CORAL="2022-09-20",
    PRO_STOCH="2023-03-09",
    EMP_HA="2021-04-27",
)
SLOW = {
    "EMA3_LONG": "2026-07-08",
    "ICHI_LONG": DATES["ICHIMOKU"],
    "EMA20_4H": "2025-11-23",
}
K_JOEL, K_ICHI, K_PIVOT, K_PRO, K_UNCAPPED, K_ICHI_SLOW = 3, 4, 5, 6, 7, 8


def since(x):
    v = np.arange(len(x), dtype=float)
    seen = np.maximum.accumulate(np.where(x, v, -np.inf))
    return pd.Series(np.where(seen >= 0, v - seen, np.nan))


def stoch(c):
    r = strength(c, 14)
    lo = r.rolling(14).min()
    k = (100 * (r - lo) / (r.rolling(14).max() - lo)).rolling(3).mean()
    return k, k.rolling(3).mean()


def recent(x):
    return x.shift(1, fill_value=False) | x.shift(2, fill_value=False)


def joel(b, lag):
    c = b.close
    fast, slow = ema(c, 50), ema(c, 200)
    bullish = (fast >= slow) & (since(crossed(fast, slow)) <= 350)
    bearish = (fast < slow) & (since(crossed(fast, slow, False)) <= 350)
    line = ema(c.shift(lag), 12) - ema(c.shift(lag), 26)
    hist = line - ema(line, 9)
    # The long signal in the published file uses the PREVIOUS absolute
    # minimum as its second alternative. Preserve the observed asymmetry.
    peak = hist == hist.rolling(10).max()
    peak_abs = hist.abs() == hist.abs().rolling(10).max()
    low_abs = hist.abs() == hist.abs().rolling(10).min()
    buy = bullish & (hist < 0) & (peak_abs | low_abs.shift(1, fill_value=False))
    sell = bearish & (hist > 0) & (peak | peak.shift(1, fill_value=False))
    return emit(b, 5, buy, sell, kind=K_JOEL)


def cloud(b):
    def midpoint(n):
        return (b.high.rolling(n).max() + b.low.rolling(n).min()) * 0.5

    a, k, z = midpoint(20), midpoint(60), midpoint(120)
    forward = (a + k) * 0.5
    top = pd.concat([forward, z], axis=1).max(axis=1, skipna=False).shift(29)
    ready = (
        (a > k) & (b.close > top) & (forward > z) & (b.close.shift(1) > top.shift(30))
    )
    start = ready & ~ready.shift(1, fill_value=False)
    finish = crossed(a, k, False) | crossed(b.close, k, False)
    return start, finish


def emp(b):
    c = (b.open + b.high + b.low + b.close) * 0.25
    prev = c.shift()
    prev.iloc[0] = (b.open.iloc[0] + b.close.iloc[0]) * 0.5
    hao = prev.ewm(alpha=0.5, adjust=False, ignore_na=True).mean().where(prev.notna())
    green = c > hao
    hah = pd.concat([b.high, c, hao], axis=1).max(axis=1, skipna=False)
    f, g = ema(b.close, 13), ema(b.close, 21)
    change = (
        crossed(f, g)
        & (b.close > f)
        & (b.close > g)
        & green
        & (c.shift() <= hao.shift())
    )
    high = b.high.rolling(24).max()
    low = b.low.rolling(24).min()
    return change.shift(fill_value=False) & green & (hah > hah.shift()) & (
        b.close >= high - 0.236 * (high - low)
    ), crossed(f, g, False)


def trend(b, period, multiple):
    width = smoothed(true_range(b), period) * multiple
    mid = (b.low + b.high) / 2.0
    lo = (mid - width).to_numpy(copy=True)
    hi = (mid + width).to_numpy(copy=True)
    price = b.close.to_numpy()
    d = np.ones(len(b), dtype="i1")
    for j in range(1, len(b)):
        k = j - 1
        if price[k] > lo[k]:
            lo[j] = max(lo[j], lo[k])
        if price[k] < hi[k]:
            hi[j] = min(hi[j], hi[k])
        if d[k] < 0:
            d[j] = 1 if price[j] > hi[k] else -1
        else:
            d[j] = -1 if price[j] < lo[k] else 1
    return d, lo, hi


def triple(b):
    k, d = stoch(b.close)
    slow = trend(b, 12, 3)
    medium = trend(b, 11, 2)
    fast = trend(b, 10, 1)
    votes = slow[0] + medium[0] + fast[0]
    trendline = ema(b.close, 200)
    buy = (b.close > trendline) & (votes >= 1) & (k < 20) & crossed(k, d)
    sell = (b.close < trendline) & (votes <= -1) & (k > 80) & crossed(k, d, False)
    sl = np.where(votes == 3, medium[1], slow[1])
    ss = np.where(votes == -3, medium[2], slow[2])
    return buy, sell, sl, ss


def pivot(b):
    assert len(b) % 96 == 0
    day = np.arange(len(b)) // 96
    hi = b.high.groupby(day).max().shift()
    low = b.low.groupby(day).min().shift()
    close = b.close.groupby(day).last().shift()
    count = b.close.groupby(day).count().shift()
    prev = (hi + low + close).where(count == 96) / 3
    typical = (b.open + b.high + b.low + b.close) / 4.0
    vwap = (typical * b.volume).groupby(day).cumsum(skipna=False) / b.volume.groupby(
        day
    ).cumsum(skipna=False)
    inside = (b.low < vwap) & (b.high > vwap)
    rise = b.close > b.open
    fall = b.close < b.open
    k, d = stoch(b.close)
    up = (k > d) & (k.shift() < d.shift())
    down = (k < d) & (k.shift() > d.shift())
    bull = bear = False
    for frac in [0.0, 0.382, 0.618, 1.0]:
        level = np.repeat((prev - frac * (hi - low)).to_numpy(), 96)
        bull = bull | ((b.low < level) & (b.close > level))
        bear = bear | ((b.high > level) & (b.close < level))
    buy = (
        recent(up)
        & recent(inside & rise)
        & bull.shift(fill_value=False)
        & rise
        & rise.shift(fill_value=False)
    )
    sell = (
        recent(down)
        & recent(inside & fall)
        & bear.shift(fill_value=False)
        & fall
        & fall.shift(fill_value=False)
    )
    return buy, sell


def coral(b):
    # Six recursive smoothers, D=0.4. A 122-day price warm-up precedes use.
    c = b.close
    h, lo = b.high, b.low
    z = 0.4
    a = c
    smooth = []
    for _ in range(6):
        a = a.ewm(alpha=1 / 7, adjust=False, ignore_na=True).mean().where(a.notna())
        smooth.append(a)
    line = (
        (1 + z) ** 3 * smooth[2]
        - 3 * z * (1 + z) ** 2 * smooth[3]
        + 3 * z**2 * (1 + z) * smooth[4]
        - z**3 * smooth[5]
    )
    up = line > line.shift()
    down = line < line.shift()
    cross_up = crossed(c, line)
    cross_dn = crossed(c, line, False)
    above = since(lo > line) < since(cross_up).shift()
    below = since(h < line) < since(cross_dn).shift()
    higher = since(cross_dn) < since(crossed(line, line.shift()))
    lower = since(cross_up) < since(crossed(line, line.shift(), False))
    pos = h.diff()
    neg = -lo.diff()
    # The smoothed TR factor cancels in both directional comparison and DX.
    p = smoothed(pos.where((pos > neg) & (pos > 0), 0.0), 14)
    m = smoothed(neg.where((neg > pos) & (neg > 0), 0.0), 14)
    adx = ((p - m).abs() * 100 / (p + m)).rolling(14).mean()
    accept = (adx > 20) & (adx > adx.shift())
    long = up & above & higher & cross_up & accept & (p > m)
    short = down & below & lower & cross_dn & accept & (m > p)
    dist = np.where(long, c - lo.rolling(5).min(), h.rolling(5).max() - c)
    return emit(b, 60, long, short, distance=dist, rr=1.5)


def pro(b):
    def compare_points(k, sign):
        # A pivot cannot be known until the bar to its right has closed.
        z = sign * k
        confirmed = (z.shift(1) >= z.shift(2)) & (z.shift(1) > z) & (k.shift(1) != 0.0)
        event = k.where(confirmed)
        latest = event.ffill()
        previous = latest.shift().where(confirmed).ffill()
        return sign * (latest - previous) < 0

    fast, slow = ema(b.close, 50), ema(b.close, 200)
    k, d = stoch(b.close)
    long = (fast > slow) & (b.close < fast) & (k < 20)
    short = (fast < slow) & (b.close > fast) & (k > 80)
    buy = long.shift(fill_value=False) & crossed(k, d) & compare_points(k, -1)
    sell = short.shift(fill_value=False) & crossed(k, d, False) & compare_points(k, 1)
    margin = 0.7 * ema(true_range(b), 14)
    sl, ss = b.low - margin, b.high + margin
    return emit(
        b,
        15,
        buy,
        sell,
        sl=sl,
        ss=ss,
        tl=3 * b.close - 2 * sl,
        ts=3 * b.close - 2 * ss,
        kind=K_PRO,
    )


def all_extra(x):
    out = {}
    b = collapse(x, 5)
    out["JOEL"] = joel(b, 0)
    out["JOEL_LIVE"] = joel(b, 1)
    b = collapse(x, 15)
    up, dn, sl, ss = triple(b)
    out["TRIPLE"] = emit(
        b,
        15,
        up,
        dn,
        sl=sl,
        ss=ss,
        tl=b.close + 1.5 * (b.close - sl).abs(),
        ts=b.close - 1.5 * (b.close - ss).abs(),
    )
    up, dn = pivot(b)
    out["PIVOT_VW"] = emit(b, 15, up, dn, close_l=dn, close_s=up, kind=K_PIVOT)
    out["PRO_STOCH"] = pro(b)
    b = collapse(x, 60)
    start, finish = cloud(b)
    out["ICHIMOKU"] = emit(b, 60, start, close_l=finish, kind=K_ICHI)
    out["ICHI_LONG"] = emit(b, 60, start, close_l=finish, kind=K_ICHI_SLOW)
    up, exit_ = emp(b)
    out["EMP_HA"] = emit(b, 60, up, close_l=exit_)
    out["CORAL"] = coral(b)
    b = collapse(x, 180)
    fast, med, slow = (ema(b.close, n) for n in (34, 120, 200))
    long = crossed(b.close, fast) & (fast > med) & (b.close > slow)
    take = crossed(fast, med, False) | (b.close < slow)
    out["EMA3_LONG"] = emit(b, 180, long, close_l=take, kind=K_UNCAPPED)
    b = collapse(x, 240)
    fast, slow = (ema(b.close, n) for n in (20, 200))
    up = crossed(fast, slow)
    down = crossed(fast, slow, False)
    out["EMA20_4H"] = emit(b, 240, up, down, close_l=down, close_s=up)
    assert out.keys() == (DATES | SLOW).keys()
    assert all((v.tickets[:, 0] < len(x) - W).all() for v in out.values())
    return out
