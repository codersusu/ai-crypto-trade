"""Causal feature assembly, keyed by first minute NOT yet completed.

Perpetual bars, spot and Coinbase clocks refer to the open of their bar.
Daily features are calculated on the full calendar before selecting signals.
"""

import numpy as np
import pandas as pd
from common import CACHE, T, MAJORS, SIDE, ms, csv, NY, WARM
from vision import minute_frame
from sim import Market, flow, when
from opportunities import raw, calendar

M2 = (
    "is_eth side opening other_open turnover20 perp_aggr rv24 rv60 dir24 dir7 funding prev40 "
    "us_change cb20 oi_change vix nasdaq"
).split()
BOTH = (
    "dvol aux_mean aux_share perp_flow spot_flow perp_int spot_int basis_ret oi "
    "cb_ret cb_int rate"
).split()
ENTRY = (
    "is_eth side opening other_open rv24 rv30 location efficiency dir7 eff24 pre60 pre24"
).split()
HOLD = (
    "rv_hold amplitude current favorable giveback adverse recent vwap_dev other_ret other_recent "
    "spot_hold perp_hold"
).split()
F = [pre + term for pre in ("at_", "four_") for term in BOTH] + ENTRY + HOLD
assert len(set(M2)) == len(M2) == 17 and len(set(F)) == len(F) == 48
NA = float("nan")
EPOCH = ms(WARM)


def past(series, window, func="median", offset=1, minimum=None):
    v = series.shift(offset).rolling(window, min_periods=minimum if minimum else window)
    return getattr(v, func)()


def change(z, w=20, b=100):
    short = past(z, w, "mean", minimum=1)
    return short - past(z, b, "mean", w + 1, 1)


def prev40(values):
    """Update after observing each completed opportunity, including rejected forecasts."""
    return values.dropna().rolling(40).mean().reindex(values.index).ffill().shift(1)


def ratio(x, y):
    return x / y if np.isfinite(y) and y > 0 else NA


def ret(z, t, k):
    return ratio(z[t - 1], z[t - 1 - k]) - 1


def rvseries(close, index):
    # 289 observations include the close preceding the first 5-minute bin
    grid = index[:, None] - np.arange(1440, -1, -5) - 1
    grid[grid < 0] = 0
    values = np.log(close[grid])
    r = np.sqrt((np.diff(values, axis=1) ** 2).sum(1))
    r[index <= 1440] = np.nan
    return r


def macros(dates, field, nth=2):
    data = pd.read_csv(CACHE / (field + ".csv"), na_values=".", index_col=0)[
        field
    ].dropna()
    if field == "NASDAQ100":
        data = data.pct_change()
    i = data.index.searchsorted(dates) - nth
    assert (i >= 0).all() and (data.index[i] < dates).all()
    return data.values[i], data.index[i].to_numpy()


def values(ts, index):
    return ts.reindex(index).to_numpy()


def cb_history(s):
    z = pd.read_parquet(CACHE / ("coinbase_" + s + ".parquet"))
    z.index = (z.start - EPOCH) // 60000
    dt = pd.to_datetime(z.start, unit="ms", utc=True)
    ny = dt.dt.tz_convert(NY)
    m = ny.dt.hour * 60 + ny.dt.minute
    days = ny.dt.strftime("%Y-%m-%d")
    hours = (m >= 570) & (m < 960)
    day = dt.dt.strftime("%Y-%m-%d")
    us = z[hours].groupby(days[hours]).volume.sum(min_count=26)
    local = z.groupby(days).volume.sum(min_count=96)
    utc = z.groupby(day).volume.sum(min_count=96)
    return z, us, local, utc


def cb_windows(frame, inputs):
    z, us, local, utc = inputs
    x = frame[frame.weekday].copy()
    i = x.t.to_numpy()
    x["cb_us"] = values(us, x.date)
    x["cb_day"] = values(local, x.date)
    x["cb_us_share"] = x.cb_us / x.cb_day
    x["cb_utc_share"] = x.cb_us / values(utc, x.date)
    # sub-period means ignore incomplete days, never use today's share
    x["us_change"] = change(x.cb_us_share)
    x["us_utc"] = change(x.cb_utc_share)
    x["us_overlap"] = past(x.cb_us_share, 20, "mean", minimum=1) - past(
        x.cb_us_share, 100, "mean", minimum=1
    )
    x["utc_overlap"] = past(x.cb_utc_share, 20, "mean", minimum=1) - past(
        x.cb_utc_share, 100, "mean", minimum=1
    )
    x["us_strict"] = past(x.cb_us_share, 20, "mean") - past(
        x.cb_us_share, 100, "mean", 21
    )
    for lag in (0, 15, 30):
        q = values(z.volume, i - 30 - lag) + values(z.volume, i - 15 - lag)
        q = pd.Series(q, index=x.index)
        x[f"cb_open_{lag}"] = q
        x[f"cb_mult_{lag}"] = q / past(q, 20, minimum=1)
    return x


def histories(m, c, cb):
    # daily state grids (including non-signal days) for both assets
    daily = []
    for s in MAJORS:
        x = cb_windows(c, cb[s])
        b = m.bars[s]
        rv = pd.Series(rvseries(b["c"], c.t.to_numpy()), index=c.index)
        x["rv24"] = rv
        x["rv60"] = x.rv24 / past(x.rv24, 60)
        x["rv30"] = rv / past(rv, 30)
        x["rv30mean"] = rv / past(rv, 30, "mean")
        x["rv30work"] = x.rv24 / past(x.rv24, 30)
        ix = x.t.to_numpy()[:, None] - np.arange(30, 0, -1)
        x["turnover"] = b["q"][ix].sum(1)
        x["turnover20"] = x.turnover / past(x.turnover, 20)
        x["asset"] = s
        daily.append(x)
    return (
        pd.concat(daily, ignore_index=True)
        .sort_values(["date", "asset"])
        .reset_index(drop=True)
    )


def external(s, kind, col):
    x = pd.read_parquet(CACHE / f"{kind}_{s}.parquet")
    return pd.Series(
        x[col].to_numpy(), index=((x.start - EPOCH) // 60000).to_numpy()
    ).to_dict()


def imbalance(b, t, period, side, base=False):
    a = "V" if base else "Q"
    v = "v" if base else "q"
    return side * (
        2 * ratio(b[a][t - period : t].sum(), b[v][t - period : t].sum()) - 1
    )


def intensity(data, t, step=1, include=False):
    # completed 30m interval ending at t, versus previous 48 such intervals
    end = t if include else t - 30
    return 48 * ratio(
        data[t - 30 : t : step].sum(), data[end - 1440 : end : step].sum()
    )


class Inputs:
    def __init__(self, m):
        self.m = m
        self.cb = {s: cb_history(s) for s in MAJORS}
        self.vol = {s: external(s, "dvol", "close") for s in MAJORS}
        self.oi = {s: external(s, "oi", "oi") for s in MAJORS}
        self.other = {s: minute_frame(s).c.to_numpy() for s in SIDE}
        self.cb_lookup = {}
        for s in MAJORS:
            z = self.cb[s][0]
            self.cb_lookup[s] = {k: z[k].to_dict() for k in ["close", "volume"]}

    def rate(self, s, t):
        b = self.m.fund[s]
        k = np.searchsorted(b["ms"], when(t), side="left") - 1
        if k < 0:
            return NA, NA
        stamp = b["ms"][k]
        assert stamp < when(t)
        return b["rate"][k], stamp

    def interest(self, s, t, lag=15):
        oi = self.oi[s]
        k = (t - lag) // 5 * 5
        return ratio(oi.get(k, NA), oi.get(k - 30, NA)) - 1

    def coin(self, s, t, lag=15):
        z = self.cb_lookup[s]
        k = (t - lag) // 15 * 15
        value = z["close"]
        volume = z["volume"]
        w = np.array([volume.get(u, NA) for u in range(k - 1470, k, 15)])
        return (
            ratio(value.get(k - 15, NA), value.get(k - 45, NA)) - 1,
            ratio(w[-2:].sum() * 48, w[:-2].sum()),
            ratio(w[-2:].sum() * 48, w[-96:].sum()),
        )

    def snapshot(self, s, u, t, pre):
        b = self.m.bars[s]
        p = self.m.spot[s]
        vol = self.vol[s]
        stamp = (t - 15) // 60 * 60 - 60
        dvol = vol.get(stamp, NA)
        r = np.array([u * ret(z, t, 30) for z in self.other.values()])
        r = r[np.isfinite(r)]
        coin, ci, inclusive = self.coin(s, t)
        rate, rt = self.rate(s, t)
        cb_end = (t - 15) // 15 * 15
        oi_end = (t - 15) // 5 * 5
        vals = [
            dvol,
            r.mean() if len(r) else NA,
            (r > 0).mean() if len(r) else NA,
            imbalance(b, t, 30, u),
            imbalance(p, t, 30, u),
            intensity(b["q"], t),
            intensity(p["q"], t),
            u * (ret(p["c"], t, 30) - ret(b["c"], t, 30)),
            self.interest(s, t),
            u * coin,
            ci,
            u * rate,
        ]
        state = dict(zip(BOTH, vals, strict=True))
        state.update(
            cb_inclusive=inclusive,
            perp_inclusive=intensity(b["q"], t, include=True),
            spot_inclusive=intensity(p["q"], t, include=True),
            perp_base=intensity(b["v"], t),
            spot_base=intensity(p["v"], t),
            oi_lag30=self.interest(s, t, 30),
            dvol_lag=vol.get(stamp - 60, NA),
            dvol_ms=when(stamp + 60),
            rate_ms=rt,
            cb_ms=when(cb_end),
            oi_ms=when(oi_end),
            count_aux=len(r),
        )
        return {pre + k: v for k, v in state.items()}


def since_entry(m, s, u, t):
    b = m.bars[s]
    p = m.spot[s]
    other = m.bars["ETH" if s == "BTC" else "BTC"]
    start = t + 1
    end = t + 241
    entry = b["o"][start]
    active = slice(start, end)
    c = b["c"][active]
    prices = np.r_[entry, c]
    vwap = ratio(b["q"][active].sum(), b["v"][active].sum())
    extrema = u * (np.array([b["h"][active].max(), b["l"][active].min()]) / entry - 1)
    favorable = extrema.max()
    adverse = extrema.min()
    returns = u * (prices / entry - 1)
    current = returns[-1]
    oth_return = other["c"][end - 1] / other["o"][start] - 1
    vals = [
        np.linalg.norm(np.diff(np.log(prices))),
        favorable - adverse,
        current,
        favorable,
        favorable - current,
        adverse,
        u * ret(b["c"], end, 30),
        u * (prices[-1] / vwap - 1),
        u * oth_return,
        u * ret(other["c"], end, 30),
        u * flow(p, start, end),
        u * flow(b, start, end),
    ]
    z = dict(zip(HOLD, vals, strict=True))
    z.update(
        rv_hold_5=np.linalg.norm(np.diff(np.log(prices[::5]))),
        close_favorable=returns.max(),
        close_adverse=returns.min(),
        close_amplitude=np.ptp(returns),
        close_giveback=returns.max() - current,
        perp_sum=imbalance(b, end, 240, u),
        spot_sum=imbalance(p, end, 240, u),
    )
    return z


def at_entry(m, s, u, t):
    b = m.bars[s]
    c = b["c"]
    high = b["h"][t - 30 : t].max()
    low = b["l"][t - 30 : t].min()
    px = c[t - 1]
    location = ratio(px - low if u == 1 else high - px, high - low)
    hr = np.diff(np.log(c[t - 1441 : t : 60]))
    seg = np.diff(c[t - 31 : t])
    return dict(
        location=location,
        efficiency=ratio(abs(seg.sum()), np.abs(seg).sum()),
        dir24=u * ret(c, t, 1440),
        dir7=u * ret(c, t, 10080),
        eff24=ratio(abs(hr.sum()), np.abs(hr).sum()),
        pre60=u * ret(c, t - 30, 60),
        pre24=u * ret(c, t - 30, 1440),
        pre7=u * ret(c, t - 30, 10080),
        base_aggr=imbalance(b, t, 30, u, True),
        pre_eff24=eff_before(c, t - 30),
    )


def eff_before(c, t):
    h = np.diff(np.log(c[t - 1441 : t : 60]))
    return ratio(abs(h.sum()), np.abs(h).sum())


def recent(y, labels):
    y = y.copy()
    y["prev40"] = prev40(labels.net_bp_4)
    y["prev40clip"] = prev40(labels.net_bp_4.clip(-500, 500))
    y["prev40partial"] = labels.net_bp_4.shift(1).rolling(40, min_periods=1).mean()
    y["prev_last_ms"] = labels.exit_ms_4.ffill().shift(1)
    y["prev40gross"] = prev40(labels.gross_4 / labels.notional_4 * 10000)
    assert (
        y.loc[y.prev_last_ms.notna(), "prev_last_ms"]
        < y.loc[y.prev_last_ms.notna(), "decision_ms"]
    ).all()
    return y


def construct(m, inputs, daily, signals, labels):
    x = signals.merge(
        daily.drop(columns=["time_utc", "xnys", "t", "weekday"]),
        on=["asset", "date"],
        validate="one_to_one",
    )
    assert (x.date == labels.date).all() and (x.asset == labels.asset).all()
    z = x[
        [
            "date",
            "t",
            "asset",
            "side",
            "turnover20",
            "rv24",
            "rv60",
            "rv30",
            "us_change",
            "us_overlap",
            "utc_overlap",
            "us_utc",
            "us_strict",
            "cb_mult_0",
            "cb_mult_15",
            "cb_mult_30",
            "rv30mean",
            "rv30work",
        ]
    ].copy()
    z["decision_ms"] = x.t.map(when)
    z["judge_ms"] = (x.t + 241).map(when)
    z["is_eth"] = (x.asset == "ETH").astype(int)
    z["opening"] = x.r.abs()
    z["other_open"] = np.where(x.asset == "ETH", x.BTC_ret, x.ETH_ret) * x.side
    z["cb20"] = x.cb_mult_0
    z["vix"], z["vix_date"] = macros(x.date.to_numpy(), "VIXCLS")
    nasdaq, z["nasdaq_date"] = macros(x.date.to_numpy(), "NASDAQ100")
    z["nasdaq"] = nasdaq * x.side
    z["vix_lag3"] = macros(x.date.to_numpy(), "VIXCLS", 3)[0]
    z["nasdaq_lag3"] = macros(x.date.to_numpy(), "NASDAQ100", 3)[0] * x.side
    items = []
    for r in x.itertuples():
        s = r.asset
        u = r.side
        t = r.t
        a = inputs.snapshot(s, u, t, "at_")
        f = inputs.snapshot(s, u, t + 241, "four_")
        e = at_entry(m, s, u, t)
        path = since_entry(m, s, u, t)
        items.append({**a, **f, **e, **path})
    z = pd.concat([z, pd.DataFrame(items)], axis=1)
    z["perp_aggr"] = z.at_perp_flow
    z["funding"] = z.at_rate
    z["oi_change"] = z.at_oi
    z["cb20_end"] = z.decision_ms
    z = recent(z, labels)
    for k in ["at", "four"]:
        limit = z.decision_ms if k == "at" else z.judge_ms
        for term in ["dvol", "oi", "cb"]:
            assert (z[k + "_" + term + "_ms"] <= limit - 900000).all()
    for col in set(M2 + F):
        assert not np.isinf(z[col]).any(), col
    return z


def build(mode):
    m = Market(mode)
    inputs = Inputs(m)
    daily = histories(m, calendar(), inputs.cb)
    lab = pd.read_csv(T / f"labels_{mode}.csv.gz", float_precision="round_trip")
    x = construct(m, inputs, daily, raw(), lab)
    csv(daily.drop(columns=["time_utc"]), f"daily_{mode}.csv.gz")
    csv(x, f"features_{mode}.csv.gz")
    print(
        mode,
        len(x),
        "M2 missing",
        x[M2].isna().sum().loc[lambda s: s > 0].to_dict(),
        "F missing",
        x[F].isna().sum().loc[lambda s: s > 0].to_dict(),
        flush=True,
    )


if __name__ == "__main__":
    for kind in ("gaps", "archive"):
        build(kind)
