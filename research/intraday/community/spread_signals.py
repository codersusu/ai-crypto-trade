"""Synchronized inputs and completed-bar pair signals, indexed by decision minute."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from statistics import NormalDist

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
import pandas as pd

from bars import single
from public_data import tags, D0, D1, funding

N = (D1 - D0).days
W = 31 * 1440
assert N == 2160 and (D0 - date(2020, 12, 1)).days * 1440 == W
LOT = {"BTC": 0.001, "ETH": 0.001, "LTC": 0.001, "XRP": 0.1, "XMR": 0.001, "NEO": 0.01}
RULES = {
    "OLS_ETH": ("BTC", "ETH", "OLS60"),
    "OLS_LTC": ("BTC", "LTC", "OLS60"),
    "OLS_XRP": ("BTC", "XRP", "OLS60"),
    "DIVERGE": ("XMR", "NEO", "DIVERGE"),
    "LOG2": ("BTC", "ETH", "LOG2"),
    "LOG2_FREE": ("BTC", "ETH", "LOG2_FREE"),
}


@dataclass
class Leg:
    coin: str
    step: float
    limit: np.ndarray
    opened: np.ndarray
    reference: np.ndarray
    turnover: np.ndarray
    high: np.ndarray
    low: np.ndarray
    mark: np.ndarray
    minute: np.ndarray
    coupon: np.ndarray
    prefix: np.ndarray
    proxy: np.ndarray
    basis: np.ndarray
    group: dict


def day(s):
    return (date.fromisoformat(s) - D0).days


def floor(c):
    k = np.arange(N)
    if c == "BTC":
        return np.select(
            [k >= day("2026-04-15"), k >= day("2023-11-02")], [50.0, 100.0], 5.0
        )
    if c in ("ETH", "LTC"):
        return np.where(
            k >= day("2023-11-02" if c == "ETH" else "2023-11-22"), 20.0, 5.0
        )
    return np.full(N, 5.0)


def leg(c):
    s = c + "USDT"
    n = N * 1440
    ref = np.full(n + W, np.nan)
    vol = np.zeros(n + W)
    out = np.full((n, 7), np.nan)
    f = funding(s)
    assert f.archive_status.eq("both").all() and f.sec.is_monotonic_increasing
    assert np.allclose(f.rate, f.last_funding_rate, rtol=0, atol=1.0e-12)
    at = f.sec.to_numpy("i8") // 60
    assert (np.diff(at) > 0).all() and (at >= 0).all() and (at < n).all()
    facts = []
    j = 0
    for tag in ("2020-12", *tags("fund")):
        x, r = single("m1", s, tag)
        facts.append(r)
        k = j + len(x)
        ref[j:k] = x[:, 3]
        vol[j:k] = np.nan_to_num(x[:, 5])
        if j:
            m, p = single("mark1", s, tag)
            facts.append(p)
            a = out[j - W : k - W]
            a[:, 0] = np.where(x[:, 5] > 0, x[:, 0], np.nan)
            a[:, 1] = np.fmax(x[:, 1], m[:, 1])
            a[:, 2] = np.fmin(x[:, 2], m[:, 2])
            a[:, 3] = np.where(m[:, 3] > 0, m[:, 3], x[:, 3])
            a[:, 4] = m[:, 0]
            a[:, 5] = np.isfinite(x[:, 3])
            a[:, 6] = np.isfinite(m[:, 3])
        j = k
    assert j == n + W
    o, h, low, z, first, px_ok, mark_ok = out.T
    z = pd.Series(z).ffill().fillna(ref[W - 1]).to_numpy()
    missing = ~np.isfinite(h)
    h = np.fmax(h, z)
    low = np.fmin(low, z)
    assert np.isfinite(z).all() and (low > 0).all() and (low <= h).all()
    expected = f.api_mark.to_numpy(float)
    proxy = ~(expected > 0)
    no_mark = proxy & ~(first[at] > 0)
    backup = np.where(o[at] > 0, o[at], z[np.maximum(at - 1, 0)])
    basis = np.where(proxy, np.where(no_mark, backup, first[at]), expected)
    assert np.isfinite(basis).all() and (basis > 0).all()
    coupon = basis * f.rate.to_numpy()
    quality = dict(
        coin=c,
        minutes=n,
        step=LOT[c],
        no_trade=int(np.isnan(o).sum()),
        missing_price=int((px_ok == 0).sum()),
        missing_mark=int((mark_ok == 0).sum()),
        no_range=int(missing.sum()),
        funding=len(at),
        fund_proxy=int(proxy.sum()),
        fund_no_mark=int(no_mark.sum()),
        proxy_no_open=int((no_mark & ~(o[at] > 0)).sum()),
        late_ms=int((f.fundingTime % 60000 > 0).sum()),
    )
    result = Leg(
        c,
        LOT[c],
        floor(c),
        o.copy(),
        ref,
        vol,
        h,
        low,
        z.copy(),
        at,
        coupon,
        np.r_[0.0, coupon.cumsum()],
        proxy,
        basis,
        quality,
    )
    return result, facts


def close_series(x, interval):
    # A missing minute anywhere invalidates that completed bar.
    b = x.reshape(-1, interval)
    return np.where(np.isfinite(b).all(axis=1), b[:, -1], np.nan)


def zscore(z):
    with np.errstate(divide="ignore", invalid="ignore"):
        sd = z.std(axis=1, ddof=1)
        return np.where(sd > 1e-14, (z[:, -1] - z.mean(axis=1)) / sd, np.nan)


def ols(a, b):
    # Price-residual signal with a frozen 60-bar fit at each new close.
    x = sliding_window_view(a, 61)
    y = sliding_window_view(b, 61)
    u, v = x[:, :-1], y[:, :-1]
    slope = (u * v).sum(axis=1) / (v * v).sum(axis=1)
    r = u - slope[:, None] * v
    curr = x[:, -1] - slope * y[:, -1]
    sd = r.std(axis=1, ddof=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.where(sd > 1e-12, (curr - r.mean(axis=1)) / sd, np.nan)
    return np.r_[np.full(60, np.nan), z]


def relative(a, b):
    delta = np.diff(a) / a[:-1] - np.diff(b) / b[:-1]
    return np.r_[np.full(71, np.nan), zscore(sliding_window_view(delta, 71))], np.r_[
        np.nan, delta
    ]


def dual(a, b):
    x = np.log(a)
    y = np.log(b)

    def stats(width):
        return np.r_[
            np.full(width - 1, np.nan), zscore(sliding_window_view(x - y, width))
        ]

    # Return correlation ends strictly before the just-completed signal bar.
    corr = pd.Series(x).diff().rolling(96).corr(pd.Series(y).diff()).shift(1).to_numpy()
    return stats(24), stats(96), corr


@dataclass
class Decisions:
    clock: np.ndarray
    side: np.ndarray
    close_long: np.ndarray
    close_short: np.ndarray


def generate(a, b, method, warm=W):
    interval = 15 if method.startswith("LOG") else 60
    assert len(a) == len(b) and warm % interval == 0
    x, y = close_series(a, interval), close_series(b, interval)
    t = (np.arange(len(x)) + 1) * interval - warm
    if method == "OLS60":
        z = ols(x, y)
        buy, sell = z <= -1, z >= 1
        close_long = (np.abs(z) <= 0.5) | sell
        close_short = (np.abs(z) <= 0.5) | buy
        state = (
            pd.Series(
                np.select([buy, sell, np.abs(z) <= 0.5], [1, -1, 0], default=np.nan)
            )
            .ffill()
            .fillna(0)
            .to_numpy()
        )
        prev = np.r_[0, state[:-1]]
        buy = buy & (prev != 1)
        sell = sell & (prev != -1)
    elif method == "DIVERGE":
        z, spread = relative(x, y)
        entry = NormalDist().inv_cdf(0.99995)
        close = NormalDist().inv_cdf(0.70)
        gap = np.abs(spread) >= 0.035
        buy, sell = (z < -entry) & gap, (z > entry) & gap
        close_long, close_short = z >= -close, z <= close
    else:
        assert method in ("LOG2", "LOG2_FREE")
        fast, slow, corr = dual(x, y)
        eligible = (corr >= 0.8) if method == "LOG2" else np.ones(len(fast), bool)
        buy, sell = (
            (fast < -2) & (slow < -2) & eligible,
            (fast > 2) & (slow > 2) & eligible,
        )
        close_long, close_short = fast >= 0, fast <= 0
    ok = (t >= 0) & (t < len(a) - warm)
    valid = ok & (buy | sell)
    return Decisions(
        t[valid], np.where(buy[valid], 1, -1), t[ok & close_long], t[ok & close_short]
    )
