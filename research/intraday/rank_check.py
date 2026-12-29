"""Lineage and selection sensitivity of the D−2 admission log.

This is a retrospective audit of the published list. The correction log and
any data-disagreement blackout are never inputs to the primary account.
A contract code is not proof of eligibility across relistings.
"""

import argparse

import numpy as np
import pandas as pd

from archive import CACHE, SOURCE, TABLE, ROOT, universe, pair, keys
from catalog import fetch, contracts, FROZEN
from daily_check import api, matches, rolling
from evaluate import OUT, periods, measure, write_csv
from membership import DAYS, candidates, funding_keys, settlement_days, read_log, GZ
from panel import CAL, raw_bars
from replay import Account, signal
from signals import HORIZONS


def older_corrections(records, cols, base):
    x = base.copy()
    p = records[
        records.old_match.eq(1)
        & records.backward_ids.eq(0)
        & records.earlier_time.eq(0)
    ]
    i, j = DAYS.get_indexer(p.day), cols.get_indexer(p.pair)
    assert min(i) >= 0 and min(j) >= 0 and not p.duplicated(["day", "pair"]).any()
    x[i, j, 0] = p.quote
    x[i, j, 1] = p.buy
    # The correction record in round 7 kept the original close even when
    # the quote amount changed. Only use the prints for a missing close.
    x[i, j, 2] = np.where(np.isfinite(x[i, j, 2]), x[i, j, 2], p.close)
    return x


def evidence():
    with np.load(CACHE / "membership_raw_True.npz") as f:
        cols = pd.Index(f["columns"])
        pub = f["cube"]
    rest = api(cols)
    base = np.where(np.isfinite(rest[:, :, :1]), rest, pub)
    records = pd.read_csv(
        TABLE / "admission_amounts.csv.gz", parse_dates=["day"]
    ).merge(
        pd.read_csv(SOURCE / "admission_prints.csv.gz", parse_dates=["day"])[
            ["day", "pair", "old_match"]
        ],
        on=["day", "pair"],
        validate="one_to_one",
    )
    x = older_corrections(records, cols, base)
    # A missing candle is not a zero. Require a fully observed day for
    # additional verification with the already selected 1m and 1h archives.
    alt = pd.read_csv(TABLE / "daily_disagreement.csv.gz", parse_dates=["day"])
    fills = []
    for row in alt.itertuples():
        i, j = DAYS.get_loc(row.day), cols.get_loc(row.pair)
        if np.isfinite(x[i, j]).all():
            continue
        for kind, n in [("m1", 1440), ("h1", 24)]:
            if kind == "m1":
                v = raw_bars(kind, row.pair, str(row.day.date()))[0][0]
            else:
                v = raw_bars(kind, row.pair, row.day.strftime("%Y-%m"))[0][
                    row.day.day - 1
                ]
            if np.isfinite(v).all() and len(v) == n:
                x[i, j] = [v[:, 5].sum(), v[:, 8].sum(), v[-1, 3]]
                fills.append((row.pair, row.day, kind))
                break
    print("extra full days", fills[:10], len(fills), flush=True)
    return cols, base, x


def identity_check(cross, cols, base):
    """Explain apparent boundary crossings, never change the lagged universe.

    The raw address check is retained. A fresh clock is supported here only
    for an old and new identity, two matching public onboarding dates, a
    positive-volume restart and an uninterrupted stretch of zero turnover.
    """
    snapshot = contracts().set_index("symbol")
    old = pd.read_csv(
        ROOT / "results/round7/listing_checks.csv",
        usecols=["symbol", "onboard"],
        keep_default_na=False,
    ).set_index("symbol")
    with np.load(FROZEN) as f:
        names = set(f["symbol"])
    candidates = cross[cross.in_old_data.eq(1) & cross.settlement_days.eq(7)].copy()
    output = []
    for symbol, g in candidates.groupby("pair"):
        name = symbol.removesuffix("USDT")
        row = snapshot.loc[symbol]
        time = pd.to_datetime(row.snapshot_onboard_utc, errors="coerce")
        other = (
            pd.to_datetime(old.loc[name, "onboard"], errors="coerce")
            if name in old.index
            else pd.NaT
        )
        multiple = name in names and name + "@" in names
        unique = g.drop_duplicates("signal")
        prior = pd.NaT
        zeros = 0
        restarts = False
        if pd.notna(time) and time.normalize() in DAYS:
            q = base[:, cols.get_loc(symbol), 0]
            idx = DAYS.get_loc(time.normalize())
            before = np.flatnonzero(q[:idx] > 0)
            if len(before):
                j = before[-1]
                prior = DAYS[j]
                zeros = int(np.sum(q[j + 1 : idx] == 0))
                restarts = bool(q[idx] > 0 and zeros > 0 and zeros == idx - j - 1)
        ages = (
            (unique.signal - time.normalize()).dt.days + 1
            if pd.notna(time)
            else pd.Series(index=unique.index, dtype=float)
        )
        verified = bool(pd.notna(time) and time == other and multiple and restarts)
        explained = (ages.ge(1) & ages.lt(90)) & verified
        explained_dates = set(unique.signal[explained])
        for method, group in g.groupby("method"):
            take = group.signal.isin(explained_dates)
            age = (
                (group.signal - time.normalize()).dt.days + 1
                if pd.notna(time)
                else pd.Series(index=group.index, dtype=float)
            )
            output.append(
                dict(
                    pair=symbol,
                    method=method,
                    first_day=group.execution.min(),
                    last_day=group.execution.max(),
                    possible=len(group),
                    last_positive_before=prior,
                    zero_days=zeros,
                    previous_onboard=other,
                    public_onboard=time,
                    distinct_identities=multiple,
                    restart_observed=restarts,
                    min_days_since_listing=age.min(),
                    max_days_since_listing=age.max(),
                    under_90_verified=int(take.sum()),
                    unexplained=int((~take).sum()),
                )
            )
            candidates.loc[group.index, "young_identity"] = take.to_numpy()
    write_csv(pd.DataFrame(output), "rank_identity")
    assert candidates.young_identity.notna().all()
    return candidates.loc[~candidates.young_identity.astype(bool)]


def compare():
    cols, base, corrected = evidence()
    a = universe()
    a["pair"] = a.symbol.map(pair)
    outside = []
    views = []
    for label, cube in [("api_zip", base), ("prints", corrected)]:
        vals = rolling(cube, cols)
        med, eligible, same = matches(a, vals)
        view = a.assign(
            method=label, recovered_median=med, eligible=eligible, match=same
        )
        view["inversion"] = view.groupby("execution").recovered_median.diff().gt(1e-5)
        view["delta_bp"] = (med / a.median30 - 1) * 10000
        other = candidates(a, *vals)
        outside.append(other.assign(method=label))
        views.append(view)
    cross = pd.concat(outside, ignore_index=True)
    req = sorted(set(funding_keys(cross)) | set(funding_keys(a)))
    extra = sorted(set(req) - set(keys("fund")))
    fetch("fund", extra, "rank_funding", 4)
    f = read_log("rank_funding", extra)
    f.to_csv(SOURCE / "rank_funding.csv", index=False)
    funding = settlement_days(req, "rank")
    sample = pd.concat(views, ignore_index=True)
    for group in (sample, cross):
        i, j = DAYS.get_indexer(group.signal), funding.columns.get_indexer(group.pair)
        assert np.all((i >= 0) & (j >= 0))
        group["settlement_days"] = funding.values[i, j].astype(int)
    sample["confirmed"] = (
        sample.eligible
        & sample.match
        & (~sample.inversion)
        & sample.settlement_days.eq(7)
    )
    sample["year"] = sample.execution.dt.year
    sample["exclusive_ok"] = sample.groupby(
        ["method", "execution"]
    ).confirmed.transform("all")
    sample["full_abs_error"] = sample.delta_bp.abs()
    other = cross[cross.in_old_data.eq(1) & cross.settlement_days.eq(7)]
    sample["challenged"] = pd.MultiIndex.from_frame(
        sample[["method", "execution"]]
    ).isin(pd.MultiIndex.from_frame(other[["method", "execution"]]))
    sample["entire_day"] = sample.exclusive_ok & ~sample.challenged
    unresolved = identity_check(cross, cols, base)
    unverified = pd.MultiIndex.from_frame(sample[["method", "execution"]]).isin(
        pd.MultiIndex.from_frame(unresolved[["method", "execution"]])
    )
    sample["identity_adjusted"] = sample.exclusive_ok & ~unverified
    fx = sample[~sample.confirmed]
    summary = (
        sample.groupby(["method", "year"])
        .agg(
            admissions=("pair", "size"),
            days=("execution", "nunique"),
            eligible_price_volume=("eligible", "sum"),
            same_median=("match", "sum"),
            inversions=("inversion", "sum"),
            all_conditions=("confirmed", "sum"),
            days_confirmed=("exclusive_ok", "sum"),
            challenger_days=("challenged", "sum"),
            days_same_boundary=("entire_day", "sum"),
            days_after_identity_check=("identity_adjusted", "sum"),
            worst_difference_bp=("full_abs_error", "max"),
        )
        .reset_index()
    )
    for k in [
        "days_confirmed",
        "challenger_days",
        "days_same_boundary",
        "days_after_identity_check",
    ]:
        assert (summary[k] % 36 == 0).all()
        summary[k] //= 36
    write_csv(summary, "rank_trace")
    fx.to_csv(TABLE / "rank_unresolved.csv.gz", compression=GZ, index=False)
    cross.to_csv(TABLE / "rank_boundary.csv.gz", compression=GZ, index=False)
    print(summary.to_string(index=False), flush=True)
    print("Unresolved by address")
    print(fx[fx.method.eq("prints")].groupby("symbol").size().nlargest(20))
    print(
        cross.groupby(["method", "in_old_data", "snapshot_type", "settlement_days"])
        .pair.agg(["nunique", "size"])
        .to_string()
    )
    print(other.groupby(["method", "pair"]).size().to_string()[:900])


def suppress(path=TABLE, names=None):
    """Stop *all* new signals on any day with a primary archive discrepancy.

    This excludes 405 complete execution dates on a data-quality criterion.
    Existing lots still exit, accrue funding and bear terminal risk.
    """
    dates = pd.read_csv(
        path / "membership_flags.csv.gz", parse_dates=["execution"]
    ).execution
    flagged = CAL.isin(dates)
    market = Account()
    stats = []
    for name in names or HORIZONS:
        q = signal(name).copy()
        q.reshape(len(CAL), 96, -1)[flagged] = 0
        base = pd.read_parquet(OUT / f"scenarios_{name}.parquet")
        base = base[base.scenario == "base"].set_index("period")
        for period, (start, end) in periods(name).items():
            d, _ = market.run(q, HORIZONS[name], start, end)
            z = measure(d)
            stats.append(
                dict(
                    rule=name,
                    period=period,
                    days=end - start,
                    suppressed_days=flagged[start:end].sum(),
                    original=base.loc[period, "cagr"],
                    cagr=z["cagr"],
                    final=z["final"],
                    drawdown=z["drawdown"],
                    entries=z["entries"],
                    original_entries=base.loc[period, "entries"],
                    forced=z["forced"],
                )
            )
    a = pd.DataFrame(stats)
    if names is None:
        write_csv(a, "admission_blackout")
    print(a.pivot(index="rule", columns="period", values="cagr").round(5).to_string())
    return a


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("modes", nargs="+", choices=["compare", "blackout"])
    for mode in p.parse_args().modes:
        {"compare": compare, "blackout": suppress}[mode]()
