"""Diagnostic only. Follow each planned announcement ticket until it exits.

The title version and latency available at the time are not fully verifiable.
These tickets are never combined with an investable strategy or compounded.
"""

from functools import lru_cache
import numpy as np
import pandas as pd
from annstudy import month_data
from panel import raw_bars, minute_to_five
from archive import TABLE, SOURCE

BUDGET = 50.0
LIMIT = 25.0
PART = 0.001
COST = 0.0012
WAITS = [5, 15, 60]
HOLDS = [15, 60, 240]
FAMILY = [(k, w, h) for k in ["list", "delist"] for w in WAITS for h in HOLDS]


@lru_cache(maxsize=32)
def recent_step(sym, day):
    prev = pd.Timestamp(day) - pd.Timedelta(days=1)
    bars = raw_bars("m1", sym, str(prev.to_period("M")))[0]
    return minute_to_five(bars[prev.day - 1 : prev.day])[2][0]


def rows(sym, time):
    a = time - pd.Timedelta(minutes=61)
    b = time + pd.Timedelta(minutes=360)
    f = pd.concat([month_data(sym, str(k)) for k in pd.period_range(a, b, freq="M")])
    m = f.loc[a:b].copy()
    m["volume"] = m.q / m.vwap
    assert len(m) == 422 and m.index[61] == time
    return m.reset_index(drop=True)


def ticket(m, i, hold, side, step):
    state = dict(
        status="",
        entry=0.0,
        reserved=0.0,
        proceeds=0.0,
        partial=False,
        retry=0,
        penalty=0.0,
        traded=0.0,
        friction=0.0,
        fund=0.0,
        price=0.0,
        pnl=0.0,
    )
    if not (step > 0):
        return dict(state, status="step")
    q = m.volume.to_numpy()
    op = m.open.to_numpy()
    vwap = m.vwap.to_numpy()
    last = m.close.to_numpy()
    rates, marks = m.rate.to_numpy(), m.settle.to_numpy()

    def units(x):
        return int(np.floor(x / step + 1e-10)) if x > 0 else 0

    if not (last[i - 1] > 0 and q[i - 1] > 0):
        return dict(state, status="previous")
    want = units(min(BUDGET / last[i - 1], PART * q[i - 1]))
    state["reserved"] = step * want * last[i - 1]
    if state["reserved"] < LIMIT - 1e-8:
        return dict(state, status="minimum")
    left = min(want, units(PART * q[i]))
    if not left:
        return dict(state, status="unfilled")
    state["partial"] = left < want
    state["entry"] = step * left * side * max(side * op[i], side * vwap[i])
    proceeds = 0.0
    fund = 0.0
    penalty = 0.0
    last_price = last[i]
    for j in range(i + 1, len(m)):
        if np.isfinite(rates[j]):
            assert marks[j] > 0
            fund -= side * left * step * rates[j] * marks[j]
        if last[j] > 0:
            last_price = last[j]
        if j < i + hold:
            continue
        top = min(units(q[j - 1] * PART), units(q[j] * PART), left)
        if top:
            proceeds += step * top * side * min(side * op[j], side * vwap[j])
            left -= top
        if not left:
            break
    traded = state["entry"] + proceeds
    if left:
        penalty = step * left * last_price * (1 if side > 0 else 5)
        proceeds += step * left * last_price
    price = side * (proceeds - state["entry"])
    pnl = price + fund - COST * traded - penalty
    return dict(
        state,
        status="residual" if left else "closed",
        proceeds=proceeds,
        retry=j - i - hold,
        penalty=penalty,
        traded=traded,
        friction=COST * traded,
        fund=fund,
        price=price,
        pnl=pnl,
    )


def daily_intervals(x):
    """Resample the same dates for every wait and hold within an event type.

    Listings and delistings have different calendars. Use simultaneous within-
    type max deviations at 97.5% and Bonferroni across both types (18 cells).
    The tiny clusters and regime drift still limit the interpretation.
    """
    g = x.groupby(["day", "delay", "minutes"]).pnl.mean().unstack(["delay", "minutes"])
    assert len(g) and np.isfinite(g.values).all() and g.shape[1] == 9
    rng = np.random.default_rng(2601)
    boot = g.values[rng.integers(len(g), size=(5000, len(g)))].mean(1)
    means = g.values.mean(0)
    sd = boot.std(0, ddof=1)
    u = np.divide(boot - means, sd, out=np.zeros_like(boot), where=sd > 0)
    q = np.quantile(np.abs(u).max(1), 0.975)
    margin = q * sd
    return {col: (m - b, m + b) for col, m, b in zip(g.columns, means, margin)}


def summarize(frame):
    out = []
    for label, selection in [
        ("all", frame),
        ("unchanged", frame[frame.clean]),
        ("unchanged_late", frame[frame.clean & (frame.day >= "2025-01-01")]),
    ]:
        for kind, g in selection.groupby("kind"):
            bounds = daily_intervals(g)
            for (lag, h), v in g.groupby(["delay", "minutes"]):
                a = v.groupby("day").pnl.mean()
                lo, hi = bounds[lag, h]
                out.append(
                    dict(
                        sample=label,
                        kind=kind,
                        delay=lag,
                        minutes=h,
                        events=len(v),
                        days=len(a),
                        submitted=(v.reserved >= LIMIT - 1e-8).sum(),
                        fills=(v.entry > 0).sum(),
                        traded_days=v[v.entry > 0].day.nunique(),
                        mean_entry=v.entry.mean(),
                        partial=v.partial.sum(),
                        retries=(v.retry > 0).sum(),
                        max_retry=v.retry.max(),
                        unresolved=(v.penalty > 0).sum(),
                        day_usdt=a.mean(),
                        day_bp=a.mean() / BUDGET * 1e4,
                        median_usdt=a.median(),
                        ex_best_usdt=a.drop(a.idxmax()).mean(),
                        worst_usdt=a.min(),
                        best_usdt=a.max(),
                        simultaneous_low_usdt=lo,
                        simultaneous_high_usdt=hi,
                        worst_ticket=v.pnl.min(),
                        total_price=v.price.sum(),
                        total_fund=v.fund.sum(),
                        total_friction=v.friction.sum(),
                        total_net=v.pnl.sum(),
                    )
                )
    return pd.DataFrame(out)


def main():
    source = pd.read_csv(SOURCE / "announcements.csv", parse_dates=["observed"])
    log = []
    for rec in source.itertuples():
        if not rec.verified_time:
            continue
        t = rec.observed.ceil("min")
        m = rows(rec.symbol, t)
        if not (m.q.iloc[:60] > 0).all():
            continue
        side = 1 if rec.kind == "list" else -1
        for delay in WAITS:
            date = (t + pd.Timedelta(minutes=delay)).strftime("%Y-%m-%d")
            grid = recent_step(rec.symbol, date)
            for hold in HOLDS:
                result = ticket(m, 61 + delay, hold, side, grid)
                log.append(
                    dict(
                        code=rec.code,
                        day=t.strftime("%Y-%m-%d"),
                        kind=rec.kind,
                        clean=rec.unchanged_proxy,
                        symbol=rec.symbol,
                        delay=delay,
                        minutes=hold,
                        step=grid,
                        **result,
                    )
                )
    f = pd.DataFrame(log)
    old = pd.read_csv(TABLE / "announcement_events.csv")
    use = old[old.status.eq("ok")].copy()
    # The unscaled comparison cannot select which tickets get replayed.
    linked = use.merge(
        f, on=["code", "symbol", "delay", "minutes"], validate="one_to_one"
    )
    complete = (linked.entry > 0) & (linked.retry == 0) & (linked.penalty == 0)
    np.testing.assert_allclose(
        (linked.pnl / linked.entry * 1e4)[complete],
        linked.model_bp[complete],
        rtol=1e-7,
        atol=1e-6,
    )
    f.to_csv(
        TABLE / "headline_tickets.csv.gz",
        index=False,
        float_format="%.11g",
        compression=dict(method="gzip", mtime=0),
    )
    out = summarize(f)
    out.to_csv(TABLE / "headline_capacity.csv", index=False, float_format="%.10g")
    print(f.status.value_counts().to_string())
    print(out.query("sample!='all' and minutes==60").round(3).to_string(index=False))


if __name__ == "__main__":
    main()
