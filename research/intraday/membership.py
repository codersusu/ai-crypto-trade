"""Recheck, never reselect, the historical round-9 ranking used by every rule.

Look up D−2 UTC daily archives, independently of the intraday panel. Include
delisted symbols. The observer groups by archive address only to look for
potential challengers to the historical cutoff. Address equality alone does
not prove a continuous listing or historical futures eligibility.
"""

import argparse
import io
from hashlib import sha256
import numpy as np
import pandas as pd

from archive import CACHE, SOURCE, TABLE, END, keys, pair, universe, location
from catalog import contracts, fetch, extras
from panel import raw_bars, csvzip
from settlements import load_direct

DAYS = pd.date_range("2020-10-01", END, inclusive="left")
GZ = dict(method="gzip", mtime=0)


def read_log(name, expected):
    df = pd.read_csv(CACHE / (name + ".csv"), dtype=str, keep_default_na=False)
    assert list(zip(df.period, df.symbol)) == expected, name
    assert df.status.isin(["404", "ok"]).all(), df.status.value_counts()
    assert df.loc[df.status.eq("ok"), "verified"].eq("1").all()
    for x in df.itertuples():
        path, _ = location(x.kind, x.period, x.symbol)
        if x.status == "ok":
            assert sha256(path.read_bytes()).hexdigest() == x.sha256
        else:
            assert not path.exists()
    return df


def valid_days(q, bought, price):
    """Only availability of signed volume matters, never its direction."""
    daily_ok = q.gt(0) & bought.ge(0) & bought.le(q)
    valid = daily_ok.rolling(14).sum().eq(14)
    old = price.notna().rolling(90).sum().eq(90)
    median = q.rolling(30).median()
    return valid, old, median


def daily(inside, full):
    cols = pd.Index(sorted(inside.symbol.unique()))
    if full:
        cols = cols.union(contracts().symbol)
    x = np.full((len(DAYS), len(cols), 3), np.nan)
    records = []
    for i, t in enumerate(inside.itertuples(), 1):
        a, counts = raw_bars("d1", t.symbol, t.period)
        k = DAYS.get_loc(pd.Timestamp(t.period))
        x[k : k + len(a), cols.get_loc(t.symbol)] = a[:, 0, :][:, [5, 8, 3]]
        if any(
            counts[col] for col in ["duplicates", "disorder", "conflicts", "invalid"]
        ):
            records.append(dict(symbol=t.symbol, month=t.period, **counts))
        if not i % 2000:
            print("daily files", i, flush=True)
    # Preserve the three raw columns for the alternative-data audit only.
    np.savez(
        CACHE / f"membership_raw_{full}.npz", cube=x, columns=cols.to_numpy(dtype=str)
    )
    records = pd.DataFrame(records, columns=["symbol", "month", *counts])
    q, b, px = [pd.DataFrame(v, index=DAYS, columns=cols) for v in x.transpose(2, 0, 1)]
    flow, old, med = valid_days(q, b, px)
    return q, flow, old, med, records


def funding_keys(a):
    needed = set()
    for k in (0, 6):
        dates = a.signal - pd.Timedelta(days=k)
        needed.update(zip(dates.dt.strftime("%Y-%m"), a.pair))
    return sorted(needed)


def presence(data, symbol, month, exceptions):
    """Count days only. Never collapse two different payments into one rate.

    Some out-of-universe equity products publish multiple records in a
    single hour. This audit asks whether there was a settlement on each
    calendar day. It has no price or rate output used by a trading ledger.
    """
    dt = pd.Period(month, "M")
    raw = pd.read_csv(
        io.BytesIO(data), header=None, skiprows=int(not data[:1].isdigit())
    )
    records = raw.drop_duplicates().sort_values(0)
    stamp = records[0].to_numpy(dtype="int64")
    rel = stamp - dt.start_time.value // 1000000
    hour = rel // 3600000
    rate = records[2].to_numpy(dtype=float)
    assert (
        (rel >= 0) & (hour < dt.days_in_month * 24) & (rel % 3600000 < 60000)
    ).all(), (symbol, month)
    assert np.isfinite(rate).all() and (np.abs(rate) < 1).all()
    counts = np.bincount(hour, minlength=dt.days_in_month * 24)
    for k in np.flatnonzero(counts > 1):
        times = stamp[hour == k]
        rates = rate[hour == k]
        exceptions.append(
            dict(
                pair=symbol,
                utc_hour=dt.start_time + pd.Timedelta(hours=int(k)),
                rows=len(times),
                distinct_ms=len(set(times)),
                distinct_rates=len(set(rates)),
                first_ms=int(times.min()),
                last_ms=int(times.max()),
            )
        )
    return counts.reshape(-1, 24).sum(axis=1) > 0


def settlement_days(items, audit=None):
    ok = pd.DataFrame(False, index=DAYS, columns=sorted({s for m, s in items}))
    collisions = []
    for m, s in items:
        path, _ = location("fund", m, s)
        if not path.exists():
            continue
        z = presence(csvzip(path), s, m, collisions)
        k = DAYS.get_loc(pd.Timestamp(m))
        ok.iloc[k : k + len(z), ok.columns.get_loc(s)] = z
    if audit:
        fields = [
            "pair",
            "utc_hour",
            "rows",
            "distinct_ms",
            "distinct_rates",
            "first_ms",
            "last_ms",
        ]
        pd.DataFrame(collisions, columns=fields).to_csv(
            TABLE / (audit + "_collisions.csv"), index=False
        )
    # Public API can retain rows no longer available as monthly archives.
    f = load_direct()
    f["date"] = pd.to_datetime(f.ts, unit="ms").dt.normalize()
    i, j = ok.index.get_indexer(f.date), ok.columns.get_indexer(f.pair)
    valid = (i >= 0) & (j >= 0)
    ok.values[i[valid], j[valid]] = True
    return ok.rolling(7).sum()


def candidates(u, q, flow, old, med):
    # Compare against the actual (lagged) 36th threshold. Include ties and
    # names that are not in the old data set, even non-crypto instruments.
    cutoff = u.loc[u["rank"] == 36].set_index("signal").median30
    possible = (
        (q >= 1.25e6)
        & (med >= 5e6)
        & (med.ge(cutoff.reindex(DAYS), axis=0))
        & flow
        & old
    )
    i, j = DAYS.get_indexer(u.signal), q.columns.get_indexer(u.pair)
    assert min(i) >= 0 and min(j) >= 0
    possible.values[i, j] = False
    r, c = np.where(possible)
    t = DAYS[r]
    other = pd.DataFrame(
        dict(
            signal=t,
            execution=t + pd.Timedelta(days=2),
            pair=q.columns[c],
            cutoff=cutoff.loc[t].values,
            daily_median=med.values[r, c],
        )
    )
    types = contracts().set_index("symbol")
    other["in_old_data"] = types.frozen.loc[other.pair].values
    other["snapshot_type"] = types.current_type.loc[other.pair].values
    return other


def run(full, jobs):
    d1 = read_log("manifest_d1", keys("d1"))
    paths = d1
    if full:
        paths = pd.concat([paths, read_log("outside_d1", extras())], ignore_index=True)
    assert not paths.duplicated(["period", "symbol"]).any()
    print("daily", paths.status.value_counts().to_dict(), flush=True)
    a = universe()
    a["pair"] = a.symbol.map(pair)
    q, flow, old, med, records = daily(paths, full)
    i, j = DAYS.get_indexer(a.signal), q.columns.get_indexer(a.pair)
    assert min(i) >= 0 and min(j) >= 0
    a["daily_median"] = med.values[i, j]
    a["med_error_bp"] = (a.daily_median / a.median30 - 1) * 1e4
    a["match"] = np.isclose(a.daily_median, a.median30, rtol=1e-8, atol=1e-5)
    a["day_ok"] = q.values[i, j] >= 1.25e6
    a["med_ok"] = a.daily_median >= 5e6
    a["flow_input_ok"] = flow.values[i, j]
    a["price_ok"] = old.values[i, j]
    a["rank_inversion"] = a.groupby("execution").daily_median.diff().gt(1e-5)
    a["old_listing"] = a.symbol.str.endswith("@")
    a["absent_final36"] = ~a.symbol.isin(a.symbol.iloc[-36:])
    fields = ["match", "day_ok", "med_ok", "flow_input_ok", "price_ok"]
    req = funding_keys(a)
    if full:
        other = candidates(a, q, flow, old, med)
        req = sorted(set(req) | set(funding_keys(other)))
    more = sorted(set(req) - set(keys("fund")))
    fetch("fund", more, "membership_funding", jobs)
    funds = read_log("membership_funding", more)
    proof = settlement_days(req, "membership" if full else None)
    for frame in [a, other] if full else [a]:
        frame["settlement_days"] = proof.values[
            DAYS.get_indexer(frame.signal), proof.columns.get_indexer(frame.pair)
        ].astype(int)
    a["fund_ok"] = a.settlement_days.eq(7)
    a["confirmed"] = a[fields + ["fund_ok"]].all(axis=1) & ~a.rank_inversion
    rows = []
    for year, g in a.groupby(a.execution.dt.year):
        rows.append(
            dict(
                year=year,
                admitted=len(g),
                **g[
                    fields
                    + [
                        "fund_ok",
                        "rank_inversion",
                        "confirmed",
                        "old_listing",
                        "absent_final36",
                    ]
                ]
                .sum()
                .to_dict(),
                max_abs_bp=g.med_error_bp.abs().max(),
                missing_median=g.daily_median.isna().sum(),
            )
        )
    result = pd.DataFrame(rows)
    print(result.to_string(index=False), flush=True)
    print("exceptions", len(a[~a.confirmed]), "bad files", len(records), flush=True)
    folder = TABLE if full else CACHE
    result.to_csv(folder / "membership.csv", index=False)
    a[~a.confirmed].to_csv(
        folder / "membership_flags.csv.gz", compression=GZ, index=False
    )
    if full:
        records.to_csv(TABLE / "daily_exceptions.csv", index=False)
        other.to_csv(TABLE / "challengers.csv.gz", compression=GZ, index=False)
        print(
            other.groupby(["in_old_data", "snapshot_type", "settlement_days"]).pair.agg(
                ["nunique", "size"]
            )
        )
        print(
            other[other.in_old_data.eq(1)]
            .groupby("pair")
            .execution.agg(["size", "min", "max"])
            .head(30)
        )
        pd.concat([paths, funds]).to_csv(
            SOURCE / "daily_membership.csv.gz", compression=GZ, index=False
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--admitted-only",
        action="store_true",
        help="quick check of logged admissions only, writes cache/",
    )
    p.add_argument("--jobs", type=int, default=4)
    arg = p.parse_args()
    run(not arg.admitted_only, arg.jobs)
