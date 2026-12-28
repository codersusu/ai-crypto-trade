"""Frozen predictors only. No account data or realized forecasts enter eligibility."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from archive import CACHE, TABLE
from panel import CAL, D, N, calendar, panel, Q, B, V, C, ACTIVE, OPEN

HORIZONS = dict(
    LIQ=60,
    FLOW=60,
    ABSORB=60,
    DROP=60,
    BUILD=60,
    OI_CTRL=60,
    MOM=60,
    REV=60,
    SHOCK=60,
    DISLOC=60,
    LAG=15,
    FUND=60,
    BASIS=240,
    ML=60,
)
ML_START = CAL.get_loc("2024-01-01")
LATE = CAL.get_loc("2025-01-01")
FREQ = 96
SEQ = D * FREQ
BATCH = 512


def as_market(array):
    """From listing-day by slot to chronological slot by lagged liquidity rank."""
    days = len(array) // N
    return array.reshape(days, N, 96).transpose(0, 2, 1).reshape(days * 96, N)


def to_end(a, periods):
    # For columns 96..191 only. No padding with data from the next row.
    return a[:, 96 - periods : 192 - periods]


def lag_sum(a, n):
    return sum(to_end(a, j) for j in range(n))


def rolling_median(x):
    # Discard 96 columns after every row boundary: every retained value
    # uses only the 96 preceding windows of the same symbol.
    r = pd.Series(x.ravel()).shift(1).rolling(96, min_periods=90).median()
    return r.to_numpy().reshape(x.shape)[:, 96:]


def ratios(f, grid, lag):
    """Compute t-lag completed signals from the preceding 15m groups.

    grid is expressed in 5m bar starts, so grid-1 is the last observable bar.
    """
    t = grid[:, None] + np.arange(-96, 96)[None, :] * 3 - lag
    tri = f[t[:, :, None] + np.array([-3, -2, -1])]
    ok = (tri[:, :, :, ACTIVE] > 0).all(2) & np.isfinite(tri[:, :, :, Q]).all(2)
    q = np.where(ok, tri[:, :, :, Q].sum(2), np.nan)
    b = np.where(ok, tri[:, :, :, B].sum(2), np.nan)
    vol = np.where(ok, tri[:, :, :, V].sum(2), np.nan)
    c = np.where(ok, tri[:, :, 2, C], np.nan)
    r15 = to_end(c, 0) / to_end(c, 1) - 1
    v = to_end(q, 0) / rolling_median(q)
    if lag:
        return r15, v, to_end(vol, 0)
    # Any missing 15m group invalidates a multi-window return.
    r60 = np.where(np.isfinite(lag_sum(q, 4)), to_end(c, 0) / to_end(c, 4) - 1, np.nan)
    r240 = np.where(
        np.isfinite(lag_sum(q, 16)), to_end(c, 0) / to_end(c, 16) - 1, np.nan
    )
    rr = np.full_like(c, np.nan)
    rr[:, 1:] = c[:, 1:] / c[:, :-1] - 1
    rv = (
        pd.Series(rr.ravel())
        .rolling(96, min_periods=90)
        .std()
        .to_numpy()
        .reshape(rr.shape)[:, 96:]
    )
    return dict(
        r15=r15,
        r60=r60,
        r240=r240,
        i15=2 * to_end(b, 0) / to_end(q, 0) - 1,
        i60=2 * lag_sum(b, 4) / lag_sum(q, 4) - 1,
        q15=to_end(q, 0),
        v=v,
        rv=rv,
    )


def settlement(rates, idx):
    # Nonzero milliseconds force another 15m grid to ensure a complete lag.
    out = np.full((len(idx), 96), np.nan)
    f = rates[idx]
    rows, h = np.where(np.isfinite(f[:, :, 0]))
    offset = 4 * h + 1 + (f[rows, h, 1] > 0).astype(int)
    out[rows, offset] = f[rows, h, 0]
    return out


def features(mode="main", days=D, sources=None):
    """Inject read-only views for prefix and alternative-feed audits."""

    def source(name):
        return sources[name] if sources is not None and name in sources else panel(name)

    _, r = calendar()
    ar = r[:days].ravel()
    f = source("flow").reshape(-1, 8)
    bank = {}
    if mode == "main":
        p = source("premium").ravel()
        rates = source("fund")
    elif mode == "oi":
        oi = source("oi").ravel()
    for i in range(0, len(ar), BATCH):
        m = ar[i : i + BATCH]
        grid = m * 288
        end = grid[:, None] + np.arange(96) * 3
        if mode == "main":
            x = ratios(f, grid, 0)
            x["premium"] = np.mean(p[end[:, :, None] + np.arange(-3, 0)], axis=2)
            x["fund"] = settlement(rates, m)
        elif mode == "oi":
            ret, v, volume = ratios(f, grid, 2)
            start_oi = oi[end - 5]
            end_oi = oi[end - 2]
            delta = end_oi - start_oi
            valid = (np.abs(delta) <= 1.01 * volume) & (start_oi > 0) & (end_oi > 0)
            x = dict(
                oi_ret=ret,
                oi_v=v,
                oi_chg=np.where(valid, delta / start_oi, np.nan),
                oi_violation=(
                    (np.abs(delta) > 1.01 * volume) & np.isfinite(delta)
                ).astype(float),
            )
        elif mode == "attribution":
            ret, _, _ = ratios(f, grid, 1)
            x = dict(iron_ret=ret)
        else:
            raise ValueError(mode)
        for k, a in x.items():
            if k not in bank:
                bank[k] = np.empty((len(ar), 96))
            bank[k][i : i + len(m)] = a
    return {k: as_market(v) for k, v in bank.items()}


def leaders(r15):
    z, r = calendar()
    symbols = z.symbol.values[r[: len(r15) // 96]]

    def col(s):
        idx = symbols == s
        assert np.all(idx.sum(1) == 1)
        return r15[np.arange(len(r15)), np.repeat(idx.argmax(1), 96)]

    btc, eth = col("BTC"), col("ETH")
    alt = ~np.isin(symbols, ["BTC", "ETH"])
    return btc, eth, alt


def cross(score, ml=False):
    """Select both tails. Ties are settled by prior liquidity, not array order reversal."""
    x = score[::16]
    out = np.zeros(score.shape, dtype=np.int8)
    valid = np.isfinite(x).sum(1) >= 24
    for side in [1, -1]:
        ids = np.argsort(-side * x, axis=1, kind="stable")[:, :3]
        rows = np.arange(len(x))[:, None]
        valid_side = (
            valid[:, None] & (side * x[rows, ids] > 0.003)
            if ml
            else np.broadcast_to(valid[:, None], ids.shape)
        )
        out[16 * rows, ids] = np.where(valid_side, side, 0)
    if not ml:
        ordered = np.sort(np.where(np.isfinite(x), x, np.inf), axis=1)
        kth = np.sort(np.where(np.isfinite(x), -x, np.inf), axis=1)
        out[::16][ordered[:, 2] >= -kth[:, 2]] = 0
    return out


def classes(x, liq, ml_prediction=None):
    a = x["r15"]
    b = x["v"]
    s = np.sign(np.nan_to_num(a)).astype(np.int8)
    shock = (np.abs(a) >= 0.015) & (b >= 3)
    p = x["premium"]
    n = len(a)
    out = {}
    out["LIQ"] = np.where(
        (np.abs(a) >= 0.01) & (liq[:n] * s >= 0.001 * x["q15"]), -s, 0
    )
    out["FLOW"] = cross(x["i60"])
    out["ABSORB"] = np.where(
        (b >= 2) & (np.abs(x["i15"]) >= 0.15) & (s * x["i15"] < 0), s, 0
    )
    out["MOM"] = cross(x["r240"])
    out["REV"] = -out["MOM"]
    out["SHOCK"] = np.where(shock, -s, 0)
    out["DISLOC"] = np.where(shock & (s * p >= 0.0015), -s, 0)
    btc, eth, alt = leaders(a)
    lead = (btc + eth) / 2
    when = np.flatnonzero((btc * eth > 0) & (np.abs(lead) >= 0.0075))
    lagged = np.zeros(a.shape, dtype=np.int8)
    projected = a[when] * np.sign(lead[when, None])
    use = alt[when // 96] & (projected < 0.5 * np.abs(lead[when, None]))
    score = np.where(use, projected, np.inf)
    ix = np.argsort(score, axis=1, kind="stable")[:, :3]
    lagged[when[:, None], ix] = np.where(
        use[np.arange(len(when))[:, None], ix], np.sign(lead[when, None]), 0
    )
    out["LAG"] = lagged
    out["FUND"] = np.where(np.abs(x["fund"]) >= 0.001, np.sign(x["fund"]), 0)
    out["BASIS"] = np.where(np.abs(p) >= 0.003, -np.sign(p), 0)
    if ml_prediction is not None:
        out["ML"] = cross(ml_prediction, ml=True)
    return {k: v.astype("i1") for k, v in out.items()}


def oi_classes(x):
    r, v, o = x["oi_ret"], x["oi_v"], x["oi_chg"]
    ok = (np.abs(r) >= 0.01) & (v >= 3) & np.isfinite(o)
    s = np.sign(np.nan_to_num(r)).astype("i1")
    return dict(
        DROP=np.where(ok & (o <= -0.01), -s, 0),
        BUILD=np.where(ok & (o >= 0.01), s, 0),
        OI_CTRL=np.where(ok, -s, 0),
    )


def regressors(x):
    slots = np.arange(0, len(x["r15"]), 16)
    a = x["r15"][slots]
    btc, eth, _ = leaders(x["r15"])
    hour = (slots % 96) / 96 * 2 * np.pi
    ones = np.ones_like(a)
    return np.stack(
        [
            x[k][slots]
            for k in ["r15", "r60", "r240", "i15", "i60", "v", "premium", "rv"]
        ]
        + [
            a - btc[slots, None],
            a - eth[slots, None],
            ones * np.arange(1, N + 1),
            ones * np.sin(hour[:, None]),
            ones * np.cos(hour[:, None]),
        ],
        axis=-1,
    )


def model(x):
    # Only the bounded 2021-23 training slice ever gets outcome labels.
    slots = np.arange(0, len(x["r15"]), 16)
    cut = (ML_START - 1) * 6
    m = panel("minute").reshape(-1, 4)
    _, r = calendar()
    start = r[slots[:cut] // 96] * 1440 + (slots[:cut, None] % 96) * 15 + 2
    assert start.max() < len(m) - 60
    p0 = m[start, OPEN]
    p1 = m[start + 60, OPEN]
    valid_entry = np.isfinite(p0) & (m[start, 3] > 0)
    ok = valid_entry & np.isfinite(p1) & (m[start + 60, 3] > 0)
    y = (p1 / p0 - 1).clip(-0.05, 0.05)
    X = regressors(x)
    complete = np.isfinite(X).all(2)
    sample = ok & complete[:cut]
    reg = HistGradientBoostingRegressor(
        loss="squared_error",
        max_iter=80,
        max_leaf_nodes=7,
        learning_rate=0.05,
        min_samples_leaf=500,
        l2_regularization=1,
        early_stopping=False,
        random_state=2601,
    )
    reg.fit(X[:cut][sample], y[sample])
    keep = complete & (slots[:, None] >= ML_START * 96)
    out = np.full(x["r15"].shape, np.nan)
    out[::16][keep] = reg.predict(X[keep])
    stats = dict(
        label_slots=int(y.size),
        missing_entry=int((~valid_entry).sum()),
        missing_exit=int((valid_entry & ~ok).sum()),
        fit=int(sample.sum()),
        forecast=int(keep.sum()),
        model_cut=CAL[ML_START - 1].strftime("%Y-%m-%d"),
        prediction_start=CAL[ML_START].strftime("%Y-%m-%d"),
    )
    return out, stats


def save(name, m):
    m = np.asarray(m, dtype="i1", order="C")
    assert m.shape == (SEQ, N) and np.isin(m, [-1, 0, 1]).all()
    np.save(CACHE / f"signal_{name}.npy", m)
    stat = dict(
        name=name,
        long=int((m > 0).sum()),
        short=int((m < 0).sum()),
        days=int(np.any(m.reshape(D, -1) != 0, axis=1).sum()),
        sha256=sha256(m.tobytes()).hexdigest(),
    )
    print(stat, flush=True)
    return stat


def build(mode):
    x = features(mode)
    for k, v in x.items():
        np.save(CACHE / ("x_" + k + ".npy"), v)
    if mode == "main":
        pred, stats = model(x)
        (TABLE / "training.json").write_text(json.dumps(stats, indent=2) + "\n")
        np.save(CACHE / "prediction.npy", pred)
        signals = classes(x, np.load(CACHE / "binance_liq.npy"), pred)
    elif mode == "oi":
        signals = oi_classes(x)
    else:
        z = np.load(CACHE / "iron_liq.npy")
        r = x["iron_ret"]
        follow = (np.abs(r) >= 0.01) & (np.sign(r) * z >= 100000)
        signals = dict(IRON=np.where(follow, -np.sign(r), 0))
    log = [save(k, m) for k, m in signals.items()]
    pd.DataFrame(log).to_csv(TABLE / f"signals_{mode}.csv", index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("modes", nargs="+", choices=["main", "oi", "attribution"])
    for what in ap.parse_args().modes:
        build(what)
