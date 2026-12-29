"""Walk-forward quarter-hour returns and order-flow decomposition.

Each row represents a UTC quarter-hour T. The ten-second response is
never an input to its own prediction. Four-hour flow signals can only
be sent after the measurement window closes.
"""

from __future__ import annotations

import json
from datetime import date
import warnings
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import lasso_path

from bars import collapse, ema
from clock_data import files, FIRST, TAGS
from public_data import D1
from quotes import sha, ROOT
import tape

NAMES = ("FLOW10", "FLOW60", "CLOCK05", "LAG", "PUBLIC", "RESIDUAL")
PUBLICATION = date(2026, 7, 21)
ALPHAS = np.logspace(-1, -5, 17)
LAGS = 12


def read(symbol):
    parts = []
    for tag in TAGS:
        out, meta = files(symbol, tag)
        stamp = json.loads(meta.read_bytes())
        assert stamp["parser"] == sha(ROOT / "clockscan.cpp")
        assert stamp["sha256"] == sha(out) and stamp["symbol"] == symbol
        assert stamp["tape"] == sha(tape.stem(symbol, tag).with_suffix(".json"))
        with np.load(out) as f:
            parts.append(f["windows"])
    windows = np.concatenate(parts)
    assert windows.shape == ((D1 - FIRST).days * 96, 3, 7)
    return windows


def wilder(x, n):
    # SMA initialization, then smoothing with alpha=1/n on the observed path.
    values = x.dropna().copy()
    if len(values) < n:
        return x * np.nan
    values.iloc[n - 1] = values.iloc[:n].mean()
    return values.iloc[n - 1 :].ewm(alpha=1 / n, adjust=False).mean().reindex(x.index)


def indicators(b):
    h, lo, c, v = b.high, b.low, b.close, b.volume
    d = c.diff()
    gain, loss = wilder(d.clip(lower=0), 24), wilder((-d).clip(lower=0), 24)
    rsi = gain / (gain + loss).replace(0, np.nan)

    def stochastic(price, high, low):
        bottom = low.rolling(24).min()
        return (price - bottom) / (high.rolling(24).max() - bottom).replace(0, np.nan)

    k = stochastic(c, h, lo)
    k_rsi = stochastic(rsi, rsi, rsi).rolling(6).mean().rolling(6).mean()
    typical = (h + lo + c) / 3
    mad = typical.rolling(24).apply(lambda a: np.abs(a - a.mean()).mean(), raw=True)
    data = dict(
        rsi=rsi,
        k=k,
        d=k.rolling(6).mean(),
        srsi=k_rsi,
        cci=(typical - typical.rolling(24).mean()) / (0.015 * mad.replace(0, np.nan)),
    )
    for prefix, z, spans in (
        ("p", c, (4, 6, 12, 20, 32, 48, 96)),
        ("v", v, (4, 6, 12, 16, 24, 32, 48)),
    ):
        for span in spans:
            data[prefix + str(span)] = z / z.rolling(span).mean().replace(0, np.nan) - 1
        macd = (ema(z, 8) - ema(z, 32)) / z.replace(0, np.nan)
        data[prefix + "macd"] = macd
        data[prefix + "diff"] = macd - ema(macd, 6)
    ad = (v * (2 * c - h - lo) / (h - lo).replace(0, np.nan)).cumsum()
    data["chaikin"] = (ema(ad, 4) - ema(ad, 32)) / v.rolling(32).mean().replace(
        0, np.nan
    )
    mid = c.rolling(24).mean()
    dev = c.rolling(24).std(ddof=0)
    for name, value in (
        ("lower", mid - 2 * dev),
        ("mid", mid),
        ("upper", mid + 2 * dev),
    ):
        data[name] = c / value.replace(0, np.nan) - 1
    data["width"] = 4 * dev / mid.replace(0, np.nan)
    assert len(data) == 28
    # Row t of b spans [T,T+15m); last eligible row spans [T-30m,T-15m).
    return pd.DataFrame(data).shift(2).replace([np.inf, -np.inf], np.nan)


def divide(a, b):
    return np.divide(a, b, where=b > 0, out=np.full_like(a, np.nan, dtype="f8"))


def inputs(x, windows):
    assert x.shape == (len(windows) * 15, 9) and windows.shape[1:] == (3, 7)
    b = collapse(x, 15)
    features = indicators(b).to_numpy()
    prior = np.r_[np.nan, windows[:-1, 2, 3]]
    r = 1e4 * np.log(
        divide(np.where(windows[:, 0, 3] > 0, windows[:, 0, 3], np.nan), prior)
    )
    flow = (
        2
        * np.c_[
            divide(windows[:, 0, 5], windows[:, 0, 4]),
            divide(x[::15, 7], x[::15, 4]),
            divide(windows[:, 1, 5], windows[:, 1, 4]),
        ]
        - 1
    )
    assert np.nanmax(abs(flow)) < 1 + 1e-8
    return r, flow, features


def lagged(x, features):
    a = pd.Series(x)
    return np.column_stack([a.shift(j) for j in range(1, LAGS + 1)] + [features])


def path(x, y, alphas):
    xm, ym = x.mean(axis=0), y.mean()
    xs, ys = x.std(axis=0), y.std()
    assert ys > 0 and np.isfinite(xs).all() and np.isfinite(ys)
    xs[xs == 0] = 1
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        penalties, coef, gaps = lasso_path(
            np.asfortranarray((x - xm) / xs),
            (y - ym) / ys,
            alphas=alphas,
            precompute=True,
            max_iter=5000000,
            tol=1e-6,
        )
    np.testing.assert_array_equal(penalties, alphas)
    beta = coef * (ys / xs[:, None])
    return beta, ym - xm @ beta, np.max(gaps)


def forecast(x, y, test):
    k = int(len(x) * 0.8)
    beta, b, g1 = path(x[:k], y[:k], ALPHAS)
    mse = ((y[k:, None] - (x[k:] @ beta + b)) ** 2).mean(axis=0)
    a = int(np.argmin(mse))
    beta, b, g2 = path(x, y, ALPHAS[a : a + 1])
    return test @ beta[:, 0] + b[0], dict(
        alpha=ALPHAS[a],
        variables=np.count_nonzero(beta),
        max_gap=max(g1, g2),
        validation_mse=mse[a],
    )


def decompose(x, y):
    means = x.mean(axis=0)
    y0 = y.mean()
    beta, _, rank, _ = np.linalg.lstsq(x - means, y - y0, rcond=None)

    def apply(z, flow):
        lag = (z[:, :LAGS] - means[:LAGS]) @ beta[:LAGS]
        public = (z[:, LAGS:] - means[LAGS:]) @ beta[LAGS:]
        return np.c_[lag, public, flow - y0 - lag - public]

    return y0, rank, apply


def valid(x):
    return np.isfinite(x).all(axis=1)


def walk(r, flow, features, first=FIRST, stop=D1):
    assert (stop - first).days * 96 == len(r) and len(flow) == len(features) == len(r)
    xr, xf = lagged(r, features), lagged(flow[:, 0], features)
    prediction = np.full(len(r), np.nan)
    components = np.full((len(r), len(NAMES)), np.nan)
    signals = np.zeros_like(components)
    records = []
    for t in pd.date_range(
        pd.Timestamp(first) + pd.DateOffset(months=6), stop, freq="MS", inclusive="left"
    ):
        j, m, n = [
            (d.date() - first).days * 96
            for d in (t - pd.DateOffset(months=6), t, t + pd.DateOffset(months=1))
        ]
        train = slice(j, m)
        test = slice(m, n)
        avail_r = valid(xr[train]) & np.isfinite(r[train])
        avail_f = valid(xf[train]) & np.isfinite(flow[train, 0])
        assert min(avail_r.mean(), avail_f.mean()) > 0.8
        prediction[test], report = forecast(
            xr[train][avail_r], r[train][avail_r], xr[test]
        )
        y0, rank, apply = decompose(xf[train][avail_f], flow[train, 0][avail_f])
        z = np.c_[flow[train], apply(xf[train], flow[train, 0])]
        threshold = np.nanquantile(np.abs(z), 0.9, axis=0)
        q = np.c_[flow[test], apply(xf[test], flow[test, 0])]
        components[test] = q
        signals[test] = np.where(np.abs(q) >= threshold, np.sign(q), 0)
        records.append(
            dict(
                month=t.strftime("%Y-%m"),
                first_train=str(first + j // 96 * date.resolution),
                train=m - j,
                test=n - m,
                train_r=avail_r.sum(),
                train_f=avail_f.sum(),
                forecasts=np.isfinite(prediction[test]).sum(),
                r_obs=np.isfinite(r[test]).sum(),
                flow_mean=y0,
                flow_rank=rank,
                **report,
                **dict(zip(NAMES, threshold, strict=True)),
            )
        )
    assert np.isin(signals, (-1, 0, 1)).all()
    return prediction, components, signals, pd.DataFrame(records)
