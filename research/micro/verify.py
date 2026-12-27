"""Reconstruct cash and positions independently from the simulated buy fills.

This cross-check works on all 864 event-path combinations. It also recomputes
no-stop margin sensitivity with a range of illustrative maintenance rates.
"""

from pathlib import Path
import numpy as np
import pandas as pd

P = Path(__file__).resolve().parent


def frame(name):
    return pd.read_csv(P / name, na_filter=False)


def verify():
    e = frame("exposure.csv")
    f = frame("funding.csv")
    m = frame("markPriceKlines.csv.gz")
    t = frame("klines.csv.gz")
    a = frame("paths.csv")
    b = frame("fills.csv")
    g = frame("events.csv")
    keys = ["pool", "date", "focus"]
    config = ["initial", "delay", "participation", "pricing"]
    groups = {k: d for k, d in b.groupby(keys + config)}
    assert len(a) == 864 and not a.duplicated(keys + config).any()
    assert len(g) == 18 and set(a.pool) == set(g.pool)
    checked = 0
    sensitivities = []
    lagged = []
    for key, x in e.groupby(keys):
        pool, day, focus = key
        x = x.set_index("symbol")
        i = x.index.get_loc(focus)
        q = x.qty.to_numpy()
        v = m[m.date == day]
        c, h, low = [
            v.pivot(index="minute", columns="symbol", values=col)[x.index].to_numpy()
            for col in "chl"
        ]
        adverse = np.where(q < 0, h, low)
        rate = np.zeros_like(c)
        for z in f[f.date == day].itertuples():
            if z.symbol in x.index:
                rate[z.ms // 60000, x.index.get_loc(z.symbol)] += z.rate * z.mark
        opening = x.cash.iloc[0] + np.dot(q, rate.sum(axis=0))
        cash = opening - (rate @ q).cumsum()
        ev = g[(g.pool == pool) & (g.date == day)].iloc[0]
        np.testing.assert_allclose((cash + c @ q)[-1], ev.eod_ignore_failure)
        for margin in (0.01, 0.02, 0.03, 0.04, 0.05, 0.10):
            stress = cash + adverse @ (q - margin * abs(q))
            close = cash + c @ (q - margin * abs(q))
            if margin == 0.05:
                np.testing.assert_allclose(
                    [stress.min(), close.min()], [ev.minute_slack, ev.close_slack]
                )
            sensitivities.append(
                dict(
                    pool=pool,
                    date=day,
                    focus=focus,
                    margin=margin,
                    stress=stress.min(),
                    close=close.min(),
                    stress_minutes=int(np.sum(stress <= 0)),
                    close_minutes=int(np.sum(close <= 0)),
                )
            )
        tape = t[(t.date == day) & (t.symbol == focus)].set_index("minute")
        for r in a[(a.pool == pool) & (a.date == day)].itertuples():
            checked += 1
            scale = r.initial / 100.0
            triggers = np.flatnonzero(h[:, i] >= 1.2 * x.o.iloc[i])
            start = int(triggers[0]) + r.delay
            # Extra capacity check. Pre-size each minute using the previous
            # minute only. Current prints can then reduce, never raise, the fill.
            if r.pricing == "vwap12":
                step = x.step.iloc[i]
                maximum = x.max_market_qty.iloc[i]
                remaining = -scale * q[i]
                capacity = 0.0
                for j in range(start, min(1440, start + 30)):
                    planned = min(remaining, tape.volume.iloc[j - 1] * r.participation)
                    available = min(
                        tape.volume.iloc[j] * r.participation, maximum if maximum > 0 else np.inf
                    )
                    realized = np.floor(min(planned, available) / step + 1e-8) * step
                    capacity += (
                        np.floor(
                            min(available, tape.volume.iloc[j - 1] * r.participation) / step + 1e-8
                        )
                        * step
                    )
                    remaining = max(0.0, remaining - realized)
                fraction = 1 - remaining / (-scale * q[i])
                assert fraction <= r.fillpct + 1e-7
                lagged.append(
                    dict(
                        pool=pool,
                        date=day,
                        focus=focus,
                        delay=r.delay,
                        initial=r.initial,
                        participation=r.participation,
                        fillpct=fraction,
                        complete=int(fraction >= 1 - 1e-8),
                        limit=capacity * 100 / (-q[i]),
                    )
                )
            fills = groups.get((*key, r.initial, r.delay, r.participation, r.pricing))
            dq = np.zeros_like(c)
            paid = np.zeros(len(c))
            if fills is not None:
                assert fills.minute.min() >= start and fills.minute.max() < start + 30
                assert (fills.units > 0).all() and not fills.minute.duplicated().any()
                assert np.allclose(
                    fills.units / x.step.iloc[i],
                    np.round(fills.units / x.step.iloc[i]),
                    rtol=0,
                    atol=1e-6,
                )
                selection = tape.loc[fills.minute]
                assert np.all(
                    fills.units.values <= r.participation * selection.volume.values + 1e-7
                )
                price = (
                    selection.quote / selection.volume * 1.0012
                    if r.pricing == "vwap12"
                    else selection.h * 1.01
                )
                dq[fills.minute, i] = fills.units
                paid[fills.minute] = fills.units.values * price.values
            np.testing.assert_allclose(dq.sum(), r.filled, atol=1e-6)
            after = scale * q + dq.cumsum(axis=0)
            before = after - dq
            done_cash = scale * opening - (paid + (before * rate).sum(axis=1)).cumsum()
            equity = done_cash[-1] + np.dot(after[-1], c[-1])
            ret = equity / (scale * x.previous.iloc[0]) - 1
            pressure = done_cash + np.minimum(
                ((before - 0.05 * abs(before)) * adverse).sum(axis=1) + paid,
                ((after - 0.05 * abs(after)) * adverse).sum(axis=1),
            )
            np.testing.assert_allclose(
                [ret, pressure.min() / (scale * x.previous.iloc[0])],
                [r.close_return_ignore_failure, r.min_slack],
                atol=1e-8,
            )
            assert int(pressure.min() <= 0) == r.failed
    assert checked == len(a)
    pd.DataFrame(lagged).to_csv(P / "lagged_volume.csv", index=False)
    out = pd.DataFrame(sensitivities)
    out.to_csv(P / "margin_sensitivity.csv", index=False)
    print(
        f"Verified {checked} exits, {len(g)} baseline cases and {len(out)} maintenance scenarios."
    )


if __name__ == "__main__":
    verify()
