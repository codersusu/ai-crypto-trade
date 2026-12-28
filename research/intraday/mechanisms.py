"""Interpret the pre-registered signs; no new strategies, leverage or thresholds.

A comparison at the same clock is still observational. Outcomes on missing
exit windows are outside the conditional diagnostics, never the trading model.
"""

import argparse
import numpy as np
import pandas as pd
from archive import CACHE, TABLE
from panel import CAL, D, N, calendar, panel
from replay import signal
from signals import ML_START, LATE, leaders
from eventstudy import legs
from evaluate import write_csv


def feature(k):
    return np.load(CACHE / f"x_{k}.npy", mmap_mode="r")


def sample_sets(x):
    last = x["end_day"] if "end_day" in x else x.day
    return [
        ("whole", x),
        ("early", x[last < ML_START]),
        ("validation", x[(x.day >= ML_START) & (last < LATE)]),
        ("late", x[x.day >= LATE]),
    ]


def correlation_score(x, y):
    # Rank IC is computed per observation time, then averaged across the day.
    a = pd.DataFrame(x).where(np.isfinite(y))
    b = pd.DataFrame(y).where(np.isfinite(x))
    finite = a.notna().sum(1) >= 24
    u = a.rank(axis=1).to_numpy()
    v = b.rank(axis=1).to_numpy()
    u = u - np.nanmean(u, axis=1, keepdims=True)
    v = v - np.nanmean(v, axis=1, keepdims=True)
    den = np.sqrt(np.nansum(u**2, 1) * np.nansum(v**2, 1))
    return np.divide(
        np.nansum(u * v, 1),
        den,
        out=np.full_like(den, np.nan),
        where=finite.to_numpy() & (den > 0),
    )


def training_audit():
    from signals import regressors
    import json

    z, r = calendar()
    x = {
        k: feature(k)
        for k in ("r15", "r60", "r240", "i15", "i60", "v", "premium", "rv")
    }
    slots = np.arange((ML_START - 1) * 6)
    rr = r[slots // 6]
    minutes = (slots % 6) * 240 + 2
    m = panel("minute")
    pair = m[rr, minutes[:, None]]
    end = m[rr, minutes[:, None] + 60]
    valid_entry = (pair[:, :, 3] > 0) & (pair[:, :, 0] > 0)
    valid_exit = (end[:, :, 3] > 0) & (end[:, :, 0] > 0)
    ret = end[:, :, 0] / pair[:, :, 0] - 1
    complete = np.isfinite(regressors(x)[: len(slots)]).all(2)
    eligible = valid_entry & valid_exit & complete
    meta = json.loads((TABLE / "training.json").read_text())
    assert valid_entry.size == meta["label_slots"]
    assert (~valid_entry).sum() == meta["missing_entry"]
    assert (valid_entry & ~valid_exit).sum() == meta["missing_exit"]
    assert eligible.sum() == meta["fit"]
    y, j = np.nonzero(~eligible)
    flag = np.select(
        [~valid_entry, ~valid_exit], ["no_entry", "no_exit"], default="no_features"
    )
    label = pd.DataFrame(
        dict(
            day=CAL[slots[y] // 6],
            minute=minutes[y],
            symbol=z.symbol.values[rr[y, j]],
            cause=flag[y, j],
            valid_entry=valid_entry[y, j],
            valid_exit=valid_exit[y, j],
            valid_features=complete[y, j],
        )
    )
    write_csv(label, "training_exclusions")
    rows = []
    for year in [2021, 2022, 2023]:
        on = CAL.year[slots // 6] == year
        vals = ret[on][eligible[on]]
        rows.append(
            dict(
                year=year,
                possible=int(on.sum() * N),
                fit=len(vals),
                no_entry=int((~valid_entry[on]).sum()),
                no_exit=int((valid_entry[on] & ~valid_exit[on]).sum()),
                no_features=int(
                    (valid_entry[on] & valid_exit[on] & ~complete[on]).sum()
                ),
                lower_clipped=int((vals < -0.05).sum()),
                upper_clipped=int((vals > 0.05).sum()),
                last_exit=str(
                    CAL[slots[on][-1] // 6]
                    + pd.Timedelta(minutes=int(minutes[on][-1] + 60))
                ),
            )
        )
    write_csv(pd.DataFrame(rows), "training_years")


def cross_section():
    training_audit()
    import warnings

    slots = np.arange(D * 96)[::16]
    all_symbols = np.zeros((D * 96, N), dtype="i1")
    all_symbols[slots] = 1
    ml = np.load(CACHE / "prediction.npy", mmap_mode="r")
    predictors = {
        "i60": feature("i60")[slots],
        "r240": feature("r240")[slots],
        "premium": feature("premium")[slots],
        "ML": ml[slots],
    }
    target = {"concurrent_60": feature("r60")[slots]}
    for h in (15, 60, 240):
        f = legs(all_symbols, h)
        a = np.full((D * 6, N), np.nan)
        a[f.slot.values // 16, f["rank"].values - 1] = f.first_bp
        target[f"next_{h}"] = a
    rows = []
    for k, x in predictors.items():
        for label, y in target.items():
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message="Mean of empty slice")
                ic = correlation_score(x, y)
            z = pd.DataFrame(dict(day=slots // 96, ic=ic)).dropna()
            for p, g in sample_sets(z):
                if not len(g):
                    continue
                dn = g.groupby("day").ic.mean()
                rows.append(
                    dict(
                        predictor=k,
                        label=label,
                        period=p,
                        slots=len(g),
                        days=len(dn),
                        mean_ic=dn.mean(),
                        median_ic=dn.median(),
                        fraction_positive=(dn > 0).mean(),
                    )
                )
    write_csv(pd.DataFrame(rows), "rank_correlations")
    predicted = predictors["ML"] * 1e4
    price = target["next_60"]
    ok = np.isfinite(predicted) & np.isfinite(price)
    index = np.nonzero(ok)
    vote = signal("ML")[slots]
    valid = pd.DataFrame(
        dict(
            day=index[0] // 6,
            forecast=predicted[ok],
            actual=price[ok],
            selected=vote[ok] != 0,
        )
    )
    labels = []
    for p, g in sample_sets(valid) + [
        (str(year), valid[CAL.year[valid.day] == year]) for year in (2024, 2025, 2026)
    ]:
        for label, v in [
            ("all", g),
            ("selected", g[g.selected]),
            ("others", g[~g.selected]),
        ]:
            if not len(v):
                continue
            e = v.actual - v.forecast
            labels.append(
                dict(
                    period=p,
                    group=label,
                    n=len(v),
                    days=v.day.nunique(),
                    mean_prediction_bp=v.forecast.mean(),
                    mean_abs_prediction_bp=v.forecast.abs().mean(),
                    mean_actual_bp=v.actual.mean(),
                    mean_signed_bp=(v.actual * np.sign(v.forecast)).mean(),
                    directional_accuracy=(v.actual * v.forecast > 0).mean(),
                    correlation=v.forecast.corr(v.actual),
                    mae_bp=e.abs().mean(),
                    rmse_bp=np.sqrt((e**2).mean()),
                    zero_rmse_bp=np.sqrt((v.actual**2).mean()),
                    r2_zero=1 - (e**2).sum() / (v.actual**2).sum(),
                )
            )
    result = pd.DataFrame(labels)
    write_csv(result, "calibration")
    print(
        result.query("group!='others' and period in ['validation','late']")
        .round(5)
        .to_string(index=False)
    )


def paired(x, case, flags, direction=True):
    """Match events by UTC decision and optional common trade direction.

    An unweighted average across matched event clusters avoids letting market-
    wide surges on a few dates dominate. This is not a causal estimator.
    """
    x = x.copy()
    x["treated"] = flags
    lines = []
    for p, g in sample_sets(x):
        if not len(g):
            continue
        valid = g.loc[g.valid].copy()
        groups = ["slot"] + (["side"] if direction else [])
        pairs = (
            valid.groupby(groups + ["treated"])[["first_bp", "net_bp"]].mean().unstack()
        )
        if len(pairs.columns) != 4:
            continue
        pairs = pairs.dropna()
        d = pairs.groupby(pairs.index.get_level_values("slot") // 96).mean()
        first = d[("first_bp", True)] - d[("first_bp", False)]
        net = d[("net_bp", True)] - d[("net_bp", False)]
        if p == "late":
            pd.DataFrame(
                dict(
                    day=d.index.to_numpy(),
                    case=case,
                    selected=d[("net_bp", True)].to_numpy(),
                    other=d[("net_bp", False)].to_numpy(),
                    difference=net.to_numpy(),
                )
            ).to_parquet(CACHE / f"matched_{case}.parquet", index=False)
        treat = valid.loc[valid.treated]
        base = valid.loc[~valid.treated]
        lines.append(
            dict(
                case=case,
                period=p,
                total=len(g),
                valid=len(valid),
                chosen=len(treat),
                peers=len(base),
                chosen_net=treat.net_bp.mean(),
                others_net=base.net_bp.mean(),
                matched_slots_sides=len(pairs),
                matched_days=len(d),
                first_chosen=d[("first_bp", True)].mean(),
                first_others=d[("first_bp", False)].mean(),
                gross_difference_bp=first.mean(),
                net_chosen=d[("net_bp", True)].mean(),
                net_others=d[("net_bp", False)].mean(),
                net_difference_bp=net.mean(),
                net_difference_median=net.median(),
                positive_days=(net > 0).mean() if len(d) else np.nan,
            )
        )
    return lines


def lookup(a, events):
    return a[events.slot.values, events["rank"].values - 1]


def matched_intervals(daily):
    """Simultaneous late-sample diagnostics for five fixed matched pairs."""
    from inference import BLOCKS, REPS, block_sums, bounds

    assert not daily.duplicated(["day", "case"]).any()
    assert daily.day.between(LATE, D - 1).all()
    assert daily.case.nunique() == 5
    a = daily.pivot(
        index="day", columns="case", values=["selected", "difference"]
    ).reindex(range(LATE, D))
    x = a.to_numpy()
    valid = np.isfinite(x)
    point = np.nanmean(x, axis=0)
    assert np.isfinite(point).all()
    result = []
    for block in BLOCKS:
        total, count = np.split(
            block_sums(np.hstack([np.nan_to_num(x), valid]), block), 2, axis=1
        )
        draws = np.divide(
            total, count, out=np.full_like(total, np.nan), where=count > 0
        )
        ci = bounds(point, draws)
        for j, (metric, case) in enumerate(a.columns):
            result.append(
                dict(
                    case=case,
                    period="late",
                    metric=metric,
                    block=block,
                    matched_days=int(valid[:, j].sum()),
                    family=len(point),
                    resamples=REPS,
                    missing=int(np.count_nonzero(count[:, j] == 0)),
                    **{k: v[j] for k, v in ci.items()},
                )
            )
    return pd.DataFrame(result)


def comparisons(oi):
    rows = []
    if not oi:
        # All eligible one-percent moves on the free liquidation sample days,
        # including the previous day's final window observed at UTC midnight.
        r = feature("r15")
        sample = np.zeros(len(r), bool)
        for day in np.flatnonzero(CAL.day == 1):
            sample[day * 96 + 1 : (day + 1) * 96 + 1] = True
        candidates = sample[:, None] & (np.abs(r) >= 0.01)
        rev = np.where(candidates, -np.sign(r), 0).astype("i1")
        q = legs(rev, 60)
        rows += paired(q, "liquidation_vs_price_only", lookup(signal("LIQ"), q) != 0)
        shock = pd.read_parquet(CACHE / "leg_SHOCK.parquet")
        rows += paired(
            shock, "dislocation_vs_other_shocks", lookup(signal("DISLOC"), shock) != 0
        )
        btc, eth, alt = leaders(r)
        lead = (btc + eth) / 2
        ok = (btc * eth > 0) & (np.abs(lead) >= 0.0075)
        trend = np.where(
            np.repeat(alt, 96, axis=0) & ok[:, None] & np.isfinite(r),
            np.sign(lead)[:, None],
            0,
        ).astype("i1")
        lag = legs(trend, 15)
        rows += paired(lag, "laggards_vs_other_alts", lookup(signal("LAG"), lag) != 0)
        fr = pd.read_parquet(CACHE / "leg_FUND.parquet")
        fr["additional"] = fr.fund_bp.abs() > 0
        parts = []
        for p, g in sample_sets(fr[fr.valid].copy()):
            for f, m in g.groupby("additional"):
                cash = m.groupby("day").net_bp.mean()
                parts.append(
                    dict(
                        period=p,
                        another_settlement=f,
                        n=len(m),
                        days=len(cash),
                        first_bp=m.first_bp.mean(),
                        price_bp=m.price_bp.mean(),
                        fund_bp=m.fund_bp.mean(),
                        net_bp=m.net_bp.mean(),
                        day_bp=cash.mean(),
                        top_asset=m.symbol.value_counts().index[0],
                        top_count=m.symbol.value_counts().max(),
                    )
                )
        write_csv(pd.DataFrame(parts), "funding_events")
    else:
        oi_events = pd.read_parquet(CACHE / "leg_OI_CTRL.parquet")
        for rule in ("DROP", "BUILD"):
            # Hold reversal orientation constant to isolate the OI condition.
            # The investable BUILD rule still tests continuation only.
            rows += paired(
                oi_events,
                rule.lower() + "_reversal_vs_other_oi",
                lookup(signal(rule), oi_events) != 0,
            )
    out = pd.DataFrame(rows)
    out.to_parquet(
        CACHE / ("paired_oi.parquet" if oi else "paired_main.parquet"), index=False
    )
    print(out.query("period=='late'").round(3).to_string(index=False))
    if oi:
        all_cases = pd.concat(
            [pd.read_parquet(CACHE / "paired_main.parquet"), out], ignore_index=True
        )
        write_csv(all_cases, "paired")
        daily = pd.concat(
            [
                pd.read_parquet(CACHE / f"matched_{case}.parquet")
                for case in all_cases.case.unique()
            ],
            ignore_index=True,
        )
        late = all_cases[all_cases.period == "late"].set_index("case")
        check = (
            daily.groupby("case")[["selected", "other", "difference"]]
            .mean()
            .loc[late.index]
        )
        np.testing.assert_allclose(
            check.to_numpy(),
            late[["net_chosen", "net_others", "net_difference_bp"]].values,
        )
        ci = matched_intervals(daily)
        write_csv(daily.assign(date=CAL[daily.day]), "paired_days", True)
        write_csv(ci, "paired_intervals")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("modes", nargs="+", choices=["main", "oi", "calibration"])
    for k in p.parse_args().modes:
        if k == "calibration":
            cross_section()
        else:
            comparisons(k == "oi")
