"""Risk and scale diagnostics, without increasing the 60% notional budget.

Calendar bootstraps do not re-estimate the model and are not forecasts. Each
path starts flat. Scale the observed per-lot net cash and the observed minute
mark extrema to the new lot count. Within a day use lower and upper bounds on
drawdown so the order of the high and low is not guessed.
"""

from dataclasses import replace
from math import ceil
import numpy as np
import pandas as pd
from common import csv
from performance import CORE, RAW, decisions, mainperiod, yearspan
from sim import BASE, CASES, Market, run, trade, stats
from baselines import orders
from opportunities import WINDOWS, within

REPS = 10000
SEED = 64562


def draws(days, rng, length):
    starts = rng.integers(days, size=(REPS, ceil(365 / length)))
    return (
        ((starts[:, :, None] + np.arange(length)) % days)
        .reshape(REPS, -1)[:, :365]
        .T.copy()
    )


def paths(m, items, plans, dates, sequence, config):
    assert (items.status == "filled").all() and (items.parts == 1).all()
    assert len(items) == len(plans) and items.date.is_unique
    trading = items.copy()
    trading["delta"] = items.net / items.lots
    trading["rise"] = (items.mtm_high - items.before) / items.lots
    trading["drop"] = (items.mtm_low - items.before) / items.lots
    trading["entry_limit"] = [
        int(m.bars[r.asset]["v"][r.entry] * 0.01 / 0.001 + 1e-10)
        for r in items.itertuples()
    ]
    trading["exit_limit"] = [
        int(m.bars[r.asset]["v"][r.end] * 0.01 / 0.001 + 1e-10)
        for r in items.itertuples()
    ]
    trading["order"] = np.arange(len(plans))
    idx = trading.set_index("date").reindex(dates)
    data = {
        c: idx[c].fillna(0).to_numpy()
        for c in (
            "reference",
            "entry_px",
            "delta",
            "rise",
            "drop",
            "entry_limit",
            "exit_limit",
            "minimum",
            "order",
        )
    }
    n = sequence.shape[1]
    cash = np.full(n, 1000.0)
    peak = cash.copy()
    upper = np.zeros(n)
    lower = upper.copy()
    count = np.zeros(n, dtype=int)
    exceptions = 0
    for ids in sequence:
        take = data["reference"][ids] > 0
        if not take.any():
            continue
        dates_idx = ids[take]
        prev = cash[take]
        ref = data["reference"][dates_idx]
        want = np.floor(config.budget * prev / ref / 0.001 + 1e-10)
        size = np.minimum(want, data["entry_limit"][dates_idx])
        needed = data["minimum"][dates_idx]
        size[
            (want * ref * 0.001 < needed)
            | (size * data["entry_px"][dates_idx] * 0.001 < needed)
        ] = 0
        count[take] += size > 0
        high = prev + size * data["rise"][dates_idx]
        low = prev + size * data["drop"][dates_idx]
        ending = prev + size * data["delta"][dates_idx]
        for j in np.flatnonzero(size > data["exit_limit"][dates_idx]):
            # Rare exception where the hypothetical account is too large
            # to liquidate in the originally observed exit minute.
            p = plans[int(data["order"][dates_idx[j]])]
            z = trade(m, p, config, prev[j], risk=True)
            high[j] = z["mtm_high"]
            low[j] = z["mtm_low"]
            ending[j] = z["after"]
            exceptions += 1
        highwater = peak[take]
        upper[take] = np.maximum(upper[take], 1 - low / np.maximum(highwater, high))
        lower[take] = np.maximum.reduce(
            [lower[take], 1 - low / highwater, 1 - ending / high]
        )
        peak[take] = np.maximum(highwater, high)
        cash[take] = ending
    assert (lower <= upper + 1e-10).all()
    return cash / 1000 - 1, count, lower, upper, exceptions


def summaries(m, d):
    samples = []
    for i, period in enumerate(("test", "late")):
        dates = pd.date_range(*WINDOWS[period], inclusive="left").strftime("%Y-%m-%d")
        sample = d[within(d, period)]
        for rule in CORE:
            plans = orders(sample, rule)
            for name in (
                ["base", "joint"]
                if rule in ("M2_8", "M2_dual", "M2_F", "M2_7")
                else ["base"]
            ):
                c = CASES[name]
                x, _ = run(m, plans, c, risk=True)
                seq = np.arange(len(dates)).reshape(-1, 1)
                total, counts, low, high, _ = paths(m, x, plans, dates, seq, c)
                check = stats(x, period)
                assert abs(total[0] - check["ret"]) < 1e-8 and counts[0] == len(x)
                assert low[0] - 1e-9 <= check["mtm_dd"] <= high[0] + 1e-9
                for length in (30, 90):
                    seq = draws(
                        len(dates),
                        np.random.default_rng(SEED + i * 200 + length),
                        length,
                    )
                    r, count, dd_low, dd_high, retry = paths(m, x, plans, dates, seq, c)
                    samples.append(
                        dict(
                            period=period,
                            rule=rule,
                            case=name,
                            block=length,
                            rep=REPS,
                            annual_p025=np.quantile(r, 0.025),
                            annual_med=np.median(r),
                            annual_p975=np.quantile(r, 0.975),
                            trades_med=np.median(count),
                            losing=(r < 0).mean(),
                            freq50=(r >= 0.50).mean(),
                            freq100=(r >= 1.0).mean(),
                            at_least_100=(count >= 100).mean(),
                            dd15_min=(dd_low >= 0.15).mean(),
                            dd15_max=(dd_high >= 0.15).mean(),
                            dd_p95_min=np.quantile(dd_low, 0.95),
                            dd_p95_max=np.quantile(dd_high, 0.95),
                            joint50_min=((r >= 0.50) & (dd_high < 0.15)).mean(),
                            joint50_max=((r >= 0.50) & (dd_low < 0.15)).mean(),
                            extra_exits=retry,
                        )
                    )
            print(period, rule, flush=True)
    csv(samples, "one_year_paths.csv")


def rolling(m, d):
    periods = []
    resets = []
    for rule in CORE:
        start, stop = WINDOWS[mainperiod(rule)]
        for a in pd.date_range(start, stop, freq="MS"):
            b = a + pd.DateOffset(years=1)
            if b > pd.Timestamp(stop):
                continue
            span = str(a.date()), str(b.date())
            t, _ = run(m, orders(d[within(d, span)], rule), BASE, risk=True)
            periods.append(dict(rule=rule, **stats(t, span)))
        for year in range(int(start[:4]), 2027):
            span = yearspan(year)
            for name, c in CASES.items():
                t, _ = run(m, orders(d[within(d, span)], rule), c, risk=True)
                values = stats(t, span)
                if year == 2026:
                    values.pop("cagr", None)
                resets.append(dict(rule=rule, year=year, case=name, **values))
    csv(periods, "rolling_year.csv.gz")
    csv(resets, "year_restarts.csv")


def stress(m, d):
    records = []
    shocks = []
    for rule in CORE:
        for period in ["all", "test", "late"] if rule in RAW else ["test", "late"]:
            s = d[within(d, period)]
            plans = orders(s, rule)
            for budget in (0.25, 0.40, 0.50, 0.60):
                c = replace(BASE, budget=budget)
                t, _ = run(m, plans, c, risk=True)
                info = stats(t, period)
                years = info["days"] / 365
                targets = {
                    f"needed_{g}": 1000 * ((1 + g / 100) ** years - 1)
                    for g in (50, 100)
                }
                avg = {
                    f"per_trade_log_bp_{g}": np.log1p(g / 100)
                    * 1e4
                    * years
                    / info["trades"]
                    for g in (50, 100)
                }
                observed = 1e4 * np.log1p(info["ret"]) / info["trades"]
                records.append(
                    dict(
                        rule=rule,
                        period=period,
                        budget=budget,
                        **targets,
                        **avg,
                        actual_log_bp=observed,
                        **info,
                    )
                )
                if budget < 0.60:
                    continue
                for u in (-1, 1):
                    q = t[(t.side == u) & (t.status == "filled")].copy()
                    if not len(q):
                        continue
                    worst = q.loc[q.exposure.idxmax()]
                    for change in (
                        [0.10, 0.25, 0.5, 1.0, 1.50, 2.0]
                        if u == -1
                        else [0.1, 0.25, 0.5, 0.75, 1.0]
                    ):
                        # Hypothetical one-step adverse mark vs actual entry.
                        # Opening/closing friction included. No funding shock.
                        price_ratio = 1 - u * change
                        fees = 0.0008 * worst.exposure * (1 + price_ratio)
                        equity = 1 - change * worst.exposure - fees
                        value = worst.exposure * price_ratio
                        shocks.append(
                            dict(
                                period=period,
                                rule=rule,
                                side=u,
                                largest_fraction=worst.exposure,
                                day=worst.date,
                                shock=change,
                                equity_fraction=equity,
                                remaining_less_maintenance_1pct=equity - 0.01 * value,
                                remaining_less_maintenance_10pct=equity - 0.10 * value,
                            )
                        )
    csv(records, "size_goal.csv")
    csv(shocks, "gap_stress.csv")


def main():
    m = Market("gaps", want_spot=False)
    d = decisions()
    rolling(m, d)
    stress(m, d)
    summaries(m, d)


if __name__ == "__main__":
    main()
