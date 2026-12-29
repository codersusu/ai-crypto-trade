"""Quarter-opening return and delayed execution checks. Units are bp per signal.

Execution tests use a fresh, fixed 1000 USDT budget per opportunity.
These descriptive tests are not a compoundable account or a round-trip
guarantee. Every allocated partial fill is closed, including exits delayed
by capacity. The zero-latency path is an optimistic diagnostic.
"""

from datetime import date
import numpy as np
import pandas as pd

from quotes import D0, D1, arrays, stem, sha, ROOT
from public_data import monthdays
from order_quality import price_path
from clock_models import PUBLICATION
from clock_data import EVAL
from execution import STEP
from uncertainty import weights
import json

DELAYS = (0, 2, 10, 120)


def paper(y, yhat):
    n = len(y)
    ok = np.isfinite(y) & np.isfinite(yhat)
    y, yhat = y[ok], yhat[ok]
    return dict(
        boundaries=n,
        observations=len(y),
        nonzero=(y != 0).sum(),
        fraction_positive=(y > 0).mean(),
        fraction_long=(yhat > 0).mean(),
        hit=(np.sign(y) == np.sign(yhat)).mean(),
        hit_nonzero=((y * yhat > 0).sum() / (y != 0).sum()),
        # A fitted intercept alone cannot identify a calibration slope. Even
        # identical floats can have a tiny nonzero computed variance.
        slope=np.cov(y, yhat, ddof=0)[0, 1] / np.var(yhat)
        if np.ptp(yhat) > 0
        else np.nan,
        r2=1 - ((y - yhat) ** 2).sum() / (y**2).sum(),
        avg_abs_prediction=np.mean(abs(yhat)),
        gross_bp=(y * np.sign(yhat)).mean(),
        constant_long_bp=y.mean(),
        sd_response=y.std(),
    )


def fills(s, y, minutes, side, delay):
    assert delay in DELAYS and np.all(minutes % 15 == 0)
    # A decision already prepared at T+0 must not size off the bar ending at T.
    # This same price/quote pair is used at every delay, including T+120.
    lag = y[minutes - 1]
    cash = np.minimum(0.001 * lag[:, 1], 250.0)
    want = np.floor(
        np.divide(cash, lag[:, 0] * STEP, out=np.zeros(len(lag)), where=lag[:, 0] > 0)
    )
    allowed = (
        (want > 0)
        & (want * STEP * lag[:, 0] + 1e-10 >= y[minutes, 2])
        & np.isfinite(side)
        & (side != 0)
    )
    first = minutes * 60 + delay
    assert (first[-1] + 10) < len(s)

    def snap(at):
        v = s[at]
        p = v[:, 0] / 1e4
        cap = np.floor(
            np.divide(0.01 * v[:, 4], STEP * p, out=np.zeros(len(at)), where=p > 0)
        )
        return p, cap

    start, capacity = snap(first)
    lots = np.where(allowed, np.minimum(capacity, want), 0)
    end, cover = snap(first + 10)
    filled = lots > 0
    pair = (start > 0) & (end > 0) & np.isfinite(side) & (side != 0)
    raw = np.full(len(side), np.nan)
    raw[pair] = 1e4 * side[pair] * np.log(end[pair] / start[pair])
    exit_dollars = end * np.minimum(lots, cover) * STEP
    remain = lots - np.minimum(lots, cover)
    extra = np.zeros(len(lots), dtype="i8")
    while (remain > 0).any():
        i = np.flatnonzero(remain > 0)
        extra[i] += 1
        assert np.all(delay + 10 + extra[i] < 900), (
            "unresolved exposure across boundary"
        )
        p, cap = snap(first[i] + 10 + extra[i])
        take = np.minimum(remain[i], cap)
        exit_dollars[i] += take * STEP * p
        remain[i] -= take
    entry_dollars = start * lots * STEP
    signed = np.where(filled, side, 0.0)
    gross = signed * (exit_dollars - entry_dollars)
    turnover = exit_dollars + entry_dollars
    after = entry_dollars * (1 + signed * 1e-4)
    closed = exit_dollars * (1 - signed * 1e-4)
    net = signed * (closed - after) - 5e-4 * (closed + after)
    # At exact settlement timestamps the zero-delay case is descriptive.
    # No scheduled settlement can be crossed by a strictly delayed observation.
    settlements = y[:, 3][y[:, 3] >= 0]
    u = np.searchsorted(settlements, first, side="right")
    future = np.r_[settlements, np.inf][u]
    assert not np.any(filled & (first + 10 + extra >= future))
    return pd.DataFrame(
        dict(
            raw=raw,
            eligible=allowed,
            filled=filled,
            partial=filled & (lots < want),
            wait=extra,
            gross=gross,
            net=net,
            turnover=turnover,
            qty=np.where(allowed, want * STEP, 0.0),
        )
    )


def economics(x):
    both = x.raw.dropna()
    one = x.filled
    t = x.turnover.sum()
    return dict(
        priced=len(both),
        first_gross_bp=both.mean(),
        hit=(both > 0).mean(),
        eligible=x.eligible.sum(),
        filled=x.filled.sum(),
        partial=x.partial.sum(),
        delayed_exits=(x.wait > 0).sum(),
        max_wait=x.wait.max(),
        turnover=t,
        gross_usdt=x.gross.sum(),
        net_usdt=x.net.sum(),
        filled_gross_bp=1e4 * np.mean((2 * x.gross / x.turnover)[one]),
        filled_net_bp=1e4 * np.mean((2 * x.net / x.turnover)[one]),
        break_even_per_side_bp=1e4 * x.gross.sum() / t,
        net_per_side_bp=1e4 * x.net.sum() / t,
    )


def matched(a, d, side, qty, delay):
    ts = (d - D0).days * 86400 + np.arange(96) * 900 + delay
    p, b, v, _ = price_path(a, ts, side)
    q, c, w, _ = price_path(a, ts + 10, -side)
    ok = (
        (v <= 1000)
        & (w <= 1000)
        & (b >= qty)
        & (c >= qty)
        & (qty > 0)
        & np.isfinite(side)
        & (abs(side) == 1)
    )
    assert (p[ok] > 0).all() and (q[ok] > 0).all()
    return ok, 1e4 * side[ok] * np.log(q[ok] / p[ok])


def match_quotes(symbol, sign, paths):
    records = []
    for tag in monthdays(EVAL, D1):
        d = date.fromisoformat(tag + "-01")
        pos = (d - EVAL).days * 96
        k = slice(pos, pos + 96)
        z = stem("td", d, symbol)
        meta = json.loads(z.with_suffix(".json").read_bytes())
        assert meta["derived"] == sha(z.with_suffix(".zst")) and meta["parser"] == sha(
            ROOT / "bookscan.cpp"
        )
        a, _ = arrays(z.with_suffix(".zst"))
        for delay, x in paths.items():
            ok, spread = matched(a, d, sign[k], x.qty.to_numpy()[k], delay)
            raw = x.raw.to_numpy()[k][ok]
            common = np.isfinite(raw)
            records.append(
                dict(
                    day=d,
                    delay=delay,
                    decisions=96,
                    matched=int(ok.sum()),
                    executable_bp=np.mean(spread),
                    net_after_5bp=np.mean(spread) - 10,
                    common=int(common.sum()),
                    bid_ask_bp=np.mean(spread[common]),
                    prints_bp=np.mean(raw[common]),
                )
            )
    return pd.DataFrame(records)


def outcomes(s, y, when, target, pred, symbol):
    assert len(when) == len(pred) == len(target) == (D1 - EVAL).days * 96
    days = pd.date_range(EVAL, D1, freq="15min", inclusive="left")
    sign = np.sign(pred)
    paths = {lag: fills(s, y, when, sign, lag) for lag in DELAYS}
    quotes = match_quotes(symbol, sign, paths)
    frame = pd.DataFrame(
        dict(paper=sign * target, **{f"delay{lag}": x.raw for lag, x in paths.items()})
    )
    frame.index = days.normalize()
    metrics, executions, intervals = [], [], []
    for period, mask in [
        ("whole", days >= pd.Timestamp(EVAL)),
        ("published", days >= pd.Timestamp(PUBLICATION)),
    ] + [(tag, days.to_period("M") == pd.Period(tag)) for tag in monthdays(EVAL, D1)]:
        metrics.append(dict(period=period, **paper(target[mask], pred[mask])))
        for delay, f in paths.items():
            executions.append(
                dict(period=period, delay=delay, **economics(f.loc[mask]))
            )
        if period in ("whole", "published"):
            z = frame.loc[mask]
            for block in (30, 90):
                if z.index.nunique() < block * 2:
                    continue
                sums = z.groupby(level=0).sum()
                counts = z.groupby(level=0).count()
                w = weights(len(sums), block)
                means = (w @ sums.to_numpy()) / (w @ counts.to_numpy())
                lo, hi = np.quantile(means, [0.025, 0.975], axis=0)
                for j, col in enumerate(z.columns):
                    intervals.append(
                        dict(
                            period=period,
                            series=col,
                            block=block,
                            mean_bp=z[col].mean(),
                            lower_bp=lo[j],
                            upper_bp=hi[j],
                        )
                    )
    return dict(
        short=pd.DataFrame(metrics),
        prices=pd.DataFrame(executions),
        book=quotes,
        interval=pd.DataFrame(intervals),
    )
