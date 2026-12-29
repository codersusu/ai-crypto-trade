"""Recover archive holes without changing eligibility, ranking or signal rules.

No imputation. Keep halted markets untradeable. The repair list is based on
raw bar validation, not on simulated actions. Re-run after building the panels.
"""

from concurrent.futures import ThreadPoolExecutor
import argparse
import zipfile
import numpy as np
import pandas as pd

from archive import CACHE, SOURCE, TABLE, retrieve
from panel import calendar, panel, raw_bars, minute_to_five, reconcile
from tapes import daily
from external import manifest


def from_prints(path, d, audit=None):
    """Check ID order at chunk boundaries. Resolve collisions symmetrically.

    In a well ordered file streaming is enough. An anomaly prompts a second
    pass over the complete file, because an ID can recur across chunk boundaries.
    Never choose one of two nonidentical records with the same trade ID.
    """
    with zipfile.ZipFile(path) as z:
        with z.open(z.namelist()[0]) as src:
            skip = int(not src.readline()[:1].isdigit())
    start = pd.Timestamp(d).value // 10**6
    kwargs = dict(header=None, compression="zip", skiprows=skip, usecols=range(6))
    report = dict(
        records=0,
        identical=0,
        conflict_rows=0,
        conflict_ids=0,
        backwards=0,
        missing_ids=0,
        largest_reversal_ms=0,
    )
    if hasattr(path, "seek"):
        path.seek(0)
    with pd.read_csv(path, chunksize=200000, **kwargs) as frames:
        result = aggregate_stream(frames, start, report)
    if result is None:
        if hasattr(path, "seek"):
            path.seek(0)
        data = pd.read_csv(path, **kwargs)
        report["records"] = len(data)
        dx = np.diff(data[4].values)
        report["backwards"] = int((dx < 0).sum())
        report["largest_reversal_ms"] = int(max(0, -dx.min(initial=0)))
        unique = data.drop_duplicates()
        report["identical"] = len(data) - len(unique)
        ids = unique[0].values
        report["missing_ids"] = int(ids.max() - ids.min() + 1 - unique[0].nunique())
        collides = unique[0].duplicated(keep=False)
        report["conflict_rows"] = int(collides.sum())
        report["conflict_ids"] = int(unique.loc[collides, 0].nunique())
        clean = unique.loc[~collides].sort_values([4, 0], kind="stable")
        result = aggregate_stream([clean], start, None)
    if audit is not None:
        audit.update(report)
    else:
        assert (
            report["conflict_rows"] == 0
            and report["identical"] == 0
            and report["backwards"] == 0
        ), (d, report)
    return result


def aggregate_stream(frames, start, report):
    out = np.full((1440, 9), np.nan)
    prev = last = -1
    for df in frames:
        if df.empty:
            continue
        idx, p, q, v, t, maker = [df[c].values for c in range(6)]
        assert (
            maker.dtype == bool and np.all(p > 0) and np.all(q > 0) and np.all(v >= 0)
        )
        if report is not None:
            di = np.diff(idx)
            if (
                (di <= 0).any()
                or idx[0] <= last
                or (np.diff(t) < 0).any()
                or t[0] < prev
            ):
                return None
            report["records"] += len(df)
            report["missing_ids"] += int((di - 1).sum()) + (
                int(idx[0] - last - 1) if last >= 0 else 0
            )
        prev, last = t[-1], idx[-1]
        g = (t - start) // 60000
        assert np.all((g >= 0) & (g < 1440))
        data = pd.DataFrame(dict(g=g, p=p, q=q, v=v, b=q * ~maker, u=v * ~maker))
        a = data.groupby("g").agg(
            o=("p", "first"),
            h=("p", "max"),
            l=("p", "min"),
            c=("p", "last"),
            vol=("q", "sum"),
            amount=("v", "sum"),
            n=("p", "size"),
            buy=("b", "sum"),
            bq=("u", "sum"),
        )
        j = a.index.values
        vals = a.values
        if not np.isnan(out[j[0], 0]):
            prior = out[j[0]]
            vals[0, 0] = prior[0]
            vals[0, 1] = max(prior[1], vals[0, 1])
            vals[0, 2] = min(prior[2], vals[0, 2])
            vals[0, 4:] += prior[4:]
        out[j] = vals
    return out


def set_day(kind, i, x, out):
    if kind == "m1":
        v, f, g = minute_to_five(x[None])
        out[0][i] = v[0]
        out[1][i] = f[0]
        out[2][i, 0] = g[0]
    elif kind == "mark":
        out[0][i] = x[:, :4]
    elif kind == "premium":
        out[0][i] = x[:, 3]
    elif kind == "m5":
        out[0][i] = reconcile(out[1][i : i + 1], x[None])[0]


def gaps(kind):
    z, _ = calendar()
    col = {"m1": "minute", "mark": "mark", "premium": "premium", "m5": "conflict"}[kind]
    a = panel(col)
    if kind == "m5":
        miss = np.sum(a < 0, 1)
    else:
        vals = a if kind == "premium" else a[:, :, 0]
        miss = np.concatenate([np.isnan(b).sum(1) for b in np.array_split(vals, 128)])
    return z.index[miss > 0].tolist()


def recover(kind):
    z, _ = calendar()
    index = CACHE / f"gaps_{kind}.csv"
    # If already repaired, re-play the same raw validation cases idempotently.
    j = gaps(kind)
    if index.exists():
        stored = pd.read_csv(index, parse_dates=False)
        if {"symbol", "date"}.issubset(stored):
            stored["date"] = pd.to_datetime(stored.date)
            matched = z.reset_index(names="row").merge(
                stored[["symbol", "date"]], on=["symbol", "date"], validate="one_to_one"
            )
            j = sorted(set(j) | set(matched.row))
    # Row numbers change when a calendar date is appended for an exit.
    z.iloc[j][["symbol", "date"]].to_csv(index, index=False)
    print("gaps", kind, len(j), flush=True)
    jobs = [
        (kind, (z.loc[i, "date"].strftime("%Y-%m-%d"), z.loc[i, "pair"]), True)
        for i in j
    ]
    with ThreadPoolExecutor(4) as pool:
        result = list(pool.map(retrieve, jobs))
    cols = ["kind", "period", "symbol", "status", "bytes", "sha256", "verified"]
    pd.DataFrame(result, columns=cols).to_csv(SOURCE / f"patch_{kind}.csv", index=False)
    arrays = {
        "m1": ["minute", "flow", "step"],
        "mark": ["mark"],
        "premium": ["premium"],
        "m5": ["conflict", "flow"],
    }
    out = [panel(s, "r+") for s in arrays[kind]]
    log = []
    rows = []
    for i, rec in zip(j, result):
        _, day, sym, status = rec[:4]
        date = pd.Timestamp(day)
        a, _ = raw_bars(kind, sym, day[:7])
        x = a[date.day - 1].copy()
        initial = hole = np.isnan(x[:, 0])
        daily_count = prints = 0
        if status == "ok":
            b, _ = raw_bars(kind, sym, day)
            take = hole & np.isfinite(b[0, :, 0])
            x[take] = b[0, take]
            daily_count = int(take.sum())
        remaining = np.isnan(x[:, 0])
        if kind == "m1" and 0 < remaining.sum() <= 20:
            path = daily(sym, day, "trades", log)
            y = from_prints(path, day)
            take = remaining & np.isfinite(y[:, 0])
            v = y[take]
            assert (
                (v[:, 4] * v[:, 2] - 1e-5 <= v[:, 5])
                & (v[:, 5] <= v[:, 4] * v[:, 1] + 1e-5)
            ).all()
            x[take] = v
            prints = int(take.sum())
        set_day(kind, i, x, out)
        rows.append(
            dict(
                day=day,
                asset=z.loc[i, "symbol"],
                eligible=bool(z.loc[i, "rank"] > 0),
                initial=int(initial.sum()),
                daily=daily_count,
                prints=prints,
                unresolved=int(np.isnan(x[:, 0]).sum()),
            )
        )
    for a in out:
        a.flush()
    if log:
        manifest("patch_prints", log)
    stat = pd.DataFrame(
        rows,
        columns=[
            "day",
            "asset",
            "eligible",
            "initial",
            "daily",
            "prints",
            "unresolved",
        ],
    )
    stat.to_csv(TABLE / f"repair_{kind}.csv", index=False)
    print(kind, stat.sum(numeric_only=True).to_dict(), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("modes", nargs="+", choices=["m1", "mark", "m5", "premium"])
    for k in p.parse_args().modes:
        recover(k)
