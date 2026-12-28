"""Event diagnostics only: delayed USD-M returns following public spot headlines.

No annualization, no unconfirmed release-time labels in the trading simulator.
"""

from functools import lru_cache
import numpy as np
import pandas as pd

from archive import TABLE, SOURCE
from panel import raw_bars, funding, MO


@lru_cache(maxsize=12)
def month_data(sym, ym):
    bars, _ = raw_bars("m1", sym, ym)
    mark, _ = raw_bars("mark", sym, ym)
    fund = funding(sym, ym)
    a = bars.reshape(-1, 9)
    with np.errstate(divide="ignore", invalid="ignore"):
        vwap = a[:, 5] / a[:, 4]
    idx = pd.date_range(ym, periods=len(a), freq="min")
    f = pd.DataFrame(dict(open=a[:, 0], vwap=vwap, close=a[:, 3], q=a[:, 5]), index=idx)
    f["rate"] = np.nan
    f["settle"] = np.nan
    f.loc[idx[::60], "rate"] = fund[:, :, 0].ravel()
    f.loc[idx[::60], "settle"] = mark[:, ::12, MO].ravel()
    return f


def minute_window(sym, t):
    left = t - pd.Timedelta(minutes=61)
    right = t + pd.Timedelta(minutes=300)
    frames = [month_data(sym, str(x)) for x in pd.period_range(left, right, freq="M")]
    return pd.concat(frames).loc[left:right].reset_index(drop=True)


def event_rows(rec):
    side = 1 if rec.kind == "list" else -1
    t = rec.observed.ceil("min")
    # Ignore the potentially contaminated minute straddling publication.
    m = minute_window(rec.symbol, t)
    btc = minute_window("BTCUSDT", t)
    before = m.iloc[:60]
    source = dict(
        code=rec.code,
        day=t.date(),
        kind=rec.kind,
        symbol=rec.symbol,
        clean=rec.unchanged_proxy,
        pre_active=int((before.q > 0).sum()),
        pre_quote=before.q.sum(min_count=1),
    )
    if not rec.verified_time or not (before.q > 0).all():
        return [
            dict(
                **source, status="unconfirmed" if not rec.verified_time else "no_pre60"
            )
        ]
    rows = []
    for delay in [5, 15, 60]:
        i = 61 + delay
        for hold in [15, 60, 240]:
            j = i + hold
            base = dict(**source, delay=delay, minutes=hold)
            if not (m.loc[i, "q"] > 0 and btc.loc[i, "q"] > 0):
                rows.append(dict(**base, status="no_entry"))
                continue
            if not (m.loc[j, "q"] > 0 and btc.loc[j, "q"] > 0):
                rows.append(dict(**base, status="no_exit"))
                continue
            op = m.open[[i, j]].values
            av = m.vwap[[i, j]].values
            a = max(side * op[0], side * av[0]) * side
            b = min(side * op[1], side * av[1]) * side
            gross = side * (op[1] / op[0] - 1)
            relative = gross - side * (btc.open[j] / btc.open[i] - 1)
            # Under the execution convention, the old position pays at exit minute.
            f = m.iloc[i + 1 : j + 1].dropna(subset=["rate"])
            fee = -side * (f.rate * f.settle).sum() / a
            needs_rate = any(
                (t + pd.Timedelta(minutes=offset)).minute == 0
                for offset in range(delay + 1, delay + hold + 1)
            )
            fx_missing = bool(
                f.settle.isna().any()
                or (
                    needs_rate
                    and m.rate.notna().sum() == 0
                    and not np.isfinite(
                        month_data(rec.symbol, str(t.to_period("M"))).rate
                    ).any()
                )
            )
            edge = side * (b / a - 1) + fee - 0.0012 * (1 + b / a)
            rows.append(
                dict(
                    **base,
                    status="missing_rate" if fx_missing else "ok",
                    entry_minute_quote=m.q[i],
                    exit_minute_quote=m.q[j],
                    gross_bp=1e4 * gross,
                    btc_adjusted_bp=1e4 * relative,
                    fund_bp=1e4 * fee,
                    frictions_bp=1e4
                    * (gross - side * (b / a - 1) + 0.0012 * (1 + b / a)),
                    model_bp=1e4 * edge if not fx_missing else np.nan,
                    capacity50=(min(m.q[i - 1], m.q[i], m.q[j - 1], m.q[j]) >= 50000),
                )
            )
    return rows


def summary(z):
    # Average within the date first: a multi-token announcement is one shock.
    d = z.groupby("day")[["gross_bp", "btc_adjusted_bp", "model_bp", "fund_bp"]].mean()
    ret = d.model_bp.values
    boot = np.random.default_rng(2601).choice(ret, size=(5000, len(ret))).mean(1)
    return dict(
        pairs=len(z),
        days=len(d),
        mean_bp=ret.mean(),
        median_bp=np.median(ret),
        win_fraction=(ret > 0).mean(),
        gross_bp=d.gross_bp.mean(),
        relative_bp=d.btc_adjusted_bp.mean(),
        fund_bp=d.fund_bp.mean(),
        capacity50=z.capacity50.astype(float).mean(),
        lo_bp=np.quantile(boot, 0.025),
        hi_bp=np.quantile(boot, 0.975),
        worst_bp=ret.min(),
        best_bp=ret.max(),
        ex_best_bp=np.sort(ret)[:-1].mean() if len(ret) > 1 else np.nan,
    )


def main():
    a = pd.read_csv(SOURCE / "announcements.csv", parse_dates=["observed"])
    x = pd.DataFrame([j for r in a.itertuples() for j in event_rows(r)])
    x.to_csv(TABLE / "announcement_events.csv", index=False, float_format="%.9g")
    valid = x[x.status == "ok"].copy()
    rows = []
    for s, sel in [
        ("all", valid),
        ("unchanged", valid[valid.clean]),
        (
            "unchanged_late",
            valid[valid.clean & (pd.to_datetime(valid.day) >= "2025-01-01")],
        ),
    ]:
        for (k, t, h), g in sel.groupby(["kind", "delay", "minutes"]):
            rows.append(dict(sample=s, kind=k, delay=t, minutes=h, **summary(g)))
    y = pd.DataFrame(rows)
    y.to_csv(TABLE / "announcement.csv", index=False, float_format="%.8g")
    print(x.groupby(["kind", "status"]).size())
    print(y.query("sample=='unchanged' and minutes==60").to_string(index=False))


if __name__ == "__main__":
    main()
