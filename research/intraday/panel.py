"""Sparse, contract-identified calendar and time-aligned USD-M archive panels.

Cache rows are (listing identity, UTC day), not ranks. Only active cells are
eligible to generate orders. Neighbouring rows are for lookbacks and exits.
"""

from functools import lru_cache
import argparse
import io
import zipfile
import numpy as np
import pandas as pd

from archive import CACHE, START, END, universe, pair, location, OUTAGES

N = 36
CAL = pd.date_range(START, END, freq="D", inclusive="left")
D = len(CAL)
EPOCH = CAL[0].value // 1_000_000
DAY = 86_400_000
# Order fields and signal fields are deliberately separate.
SHAPES = {
    "minute": (1440, 4),
    "flow": (288, 8),
    "step": (1,),
    "mark": (288, 4),
    "premium": (288,),
    "fund": (24, 2),
    "oi": (288,),
    "conflict": (288,),
}
KINDS = {
    "m1": ["minute", "flow", "step"],
    "m5": ["conflict"],
    "mark": ["mark"],
    "premium": ["premium"],
    "fund": ["fund"],
    "oi": ["oi"],
}
OPEN, VWAP, CLOSE, VOLUME = range(4)
Q, B, V, C, COUNT, ACTIVE, LOW, HIGH = range(8)
MO, MH, ML, MC = range(4)


@lru_cache(maxsize=1)
def calendar():
    a = universe(N)
    base = a[["execution", "symbol"]].rename(columns={"execution": "date"})
    # An order held during a 24h outage needs an exit day even if it is
    # no longer in the rankings. Apply to the entire pre-outage population,
    # independent of realized trades and the availability of later prices.
    delayed = base[(base.date + pd.Timedelta(days=1)).isin(pd.DatetimeIndex(OUTAGES))]
    resume = delayed.assign(date=delayed.date + pd.Timedelta(days=2))
    z = pd.concat(
        [base.assign(date=base.date + pd.Timedelta(days=i)) for i in [0, -1, -2, 1]]
        + [resume]
    )
    z = (
        z[z.date < END]
        .drop_duplicates()
        .sort_values(["symbol", "date"])
        .reset_index(drop=True)
    )
    z["day"] = (z.date - CAL[0]).dt.days
    z["id"] = pd.factorize(z.symbol, sort=True)[0]
    z["month"] = z.date.dt.strftime("%Y-%m")
    z["pair"] = z.symbol.map(pair)
    z["rank"] = -1
    r = pd.MultiIndex.from_frame(z[["date", "symbol"]]).get_indexer(
        pd.MultiIndex.from_frame(base)
    )
    assert np.all(r >= 0)
    z.loc[r, "rank"] = a["rank"].values
    for lag in (1, 2):
        assert np.all(z.id.values[r - lag] == z.id.values[r])
        assert np.all(z.day.values[r - lag] + lag == z.day.values[r])
    assert np.all(z.day.values[r[:-N] + 1] == z.day.values[r[:-N]] + 1)
    assert np.all(z.id.values[r[:-N] + 1] == z.id.values[r[:-N]])
    before = CAL.get_indexer(pd.DatetimeIndex(OUTAGES) - pd.Timedelta(days=1))
    assert min(before) >= 0
    overnight = r.reshape(D, N)[before].ravel()
    assert np.all(z.id.values[overnight + 2] == z.id.values[overnight])
    assert np.all(z.day.values[overnight + 2] == z.day.values[overnight] + 2)
    return z, r.reshape(D, N)


def panel(name, mode="r"):
    z, _ = calendar()
    dtype = np.int8 if name == "conflict" else np.float64
    f = CACHE / (name + ".npy")
    shape = (len(z), *SHAPES[name])
    if mode == "w+":
        return np.lib.format.open_memmap(f, mode, dtype=dtype, shape=shape)
    a = np.load(f, mmap_mode=mode)
    assert a.dtype == dtype and a.shape == shape
    return a


def csvzip(path):
    with zipfile.ZipFile(path) as z:
        assert len(z.namelist()) == 1
        b = z.read(z.namelist()[0]).lstrip(b"\xef\xbb\xbf")
    return b


def raw_bars(kind, symbol, month):
    """Return dense calendar by open time. Invalid/conflicting observations stay NaN."""
    is_day = len(month) == 10
    dt = pd.Period(month, "D" if is_day else "M")
    mins = {"d1": 1440, "h1": 60, "m1": 1, "mark1": 1, "premium1": 1}.get(kind, 5)
    k = 1440 // mins
    vals = np.full((k * (1 if is_day else dt.days_in_month), 9), np.nan)
    path, _ = location(kind, month, symbol)
    stat = dict(rows=0, duplicates=0, conflicts=0, disorder=0, invalid=0, zero=0)
    api = CACHE / f"api/{kind}/{symbol}_{month}.csv"
    if path.exists():
        data = csvzip(path)
    elif kind in ("mark", "premium") and not symbol.isascii() and api.exists():
        data = api.read_bytes()
        stat["api"] = 1
    else:
        return vals.reshape(-1, k, 9), stat
    cols = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    df = pd.read_csv(
        io.BytesIO(data),
        header=None,
        skiprows=int(not data[:1].isdigit()),
        usecols=cols,
        dtype=float,
    )
    stat["rows"] = len(df)
    stat["disorder"] = int((df[0].diff() < 0).sum())
    df = df.drop_duplicates()
    stat["duplicates"] = stat["rows"] - len(df)
    dup = df[0].duplicated(keep=False)
    stat["conflicts"] = int(dup.sum())
    df = df[~dup]
    t = df[0].values
    origin = dt.start_time.value // 1000000
    stride = 60000 * mins
    idx = ((t - origin) // stride).astype(np.int64)
    assert np.all((idx >= 0) & (idx < len(vals)) & (t == origin + idx * stride)), (
        kind,
        symbol,
        month,
    )
    ok = df[6].values == t + stride - 1
    a = df[[1, 2, 3, 4, 5, 7, 8, 9, 10]].to_numpy()
    o, h, lo, c, v, q, n, b, bq = a.T
    ok &= (
        np.all(np.isfinite(a[:, :4]), axis=1)
        & (h >= np.maximum(o, c))
        & (lo <= np.minimum(o, c))
    )
    if kind not in ("premium", "premium1"):
        ok &= lo > 0
    if kind in ("m1", "m5", "d1", "h1"):
        ok &= (
            np.all(np.isfinite(a), axis=1)
            & (v >= 0)
            & (q >= 0)
            & (n >= 0)
            & (b >= 0)
            & (bq >= 0)
        )
        ok &= (
            (b <= v + 1e-7)
            & (bq <= q + 1e-5)
            & ((v == 0) == (q == 0))
            & ((n == 0) == (v == 0))
        )
        ok &= (
            (v * lo - 1e-5 <= q)
            & (v * h + 1e-5 >= q)
            & (b * lo - 1e-5 <= bq)
            & (b * h + 1e-5 >= bq)
        )
        stat["zero"] = int((ok & (v == 0)).sum())
    stat["invalid"] = int((~ok).sum())
    vals[idx[ok]] = a[ok]
    return vals.reshape(-1, k, 9), stat


def minute_to_five(a):
    """Do not fill holes or silently replace a missing minute by a longer interval."""
    o, h, lo, c, v, q, n, b, bq = np.moveaxis(a, 2, 0)
    px = np.divide(q, v, out=np.full_like(q, np.nan), where=v > 0)
    micro = np.stack([o, px, c, v], axis=2)

    def bins(x):
        return x.reshape(len(a), 288, 5)

    flow = np.stack(
        [
            bins(q).sum(2),
            bins(bq).sum(2),
            bins(v).sum(2),
            bins(c)[:, :, -1],
            bins(n).sum(2),
            bins(v > 0).sum(2),
            bins(lo).min(2),
            bins(h).max(2),
        ],
        axis=2,
    )
    # Derive the observed grid only. It will be lagged a full day at order time.
    whole = np.concatenate([v, b], axis=1)
    scale = np.where(np.max(np.nan_to_num(whole), axis=1) > 1e12, 1, 10**6)
    integers = np.rint(np.nan_to_num(whole) * scale[:, None]).astype("i8")
    grid = np.gcd.reduce(integers, axis=1) / scale
    grid[(v > 0).sum(1) < 720] = np.nan
    return micro, flow, grid


def reconcile(ref, a):
    # -1 lack of independent resolution, 0 agreement, 1 material difference
    cols = a[:, :, [5, 8, 4, 3, 6, 2, 1]]
    vals = ref[:, :, [Q, B, V, C, COUNT, LOW, HIGH]]
    complete = np.isfinite(vals).all(2) & np.isfinite(cols).all(2)
    ok = np.isclose(vals, cols, rtol=1e-8, atol=1e-6).all(2)
    return np.where(complete, (~ok).astype(int), -1).astype("i1")


def funding(symbol, month):
    dt = pd.Period(month, "M")
    x = np.full((dt.days_in_month * 24, 2), np.nan)
    path, _ = location("fund", month, symbol)
    if path.exists():
        data = csvzip(path)
        a = pd.read_csv(
            io.BytesIO(data), header=None, skiprows=int(not data[:1].isdigit())
        ).drop_duplicates()
        a = a.sort_values(0)
        t = a[0].astype("int64").values - dt.start_time.value // 1000000
        hour = t // 3600000
        assert np.all((hour >= 0) & (hour < len(x)) & (t % 3600000 < 60000)), (
            symbol,
            month,
            t[:4],
        )
        assert len(np.unique(hour)) == len(hour)
        x[hour, 0] = a[2].astype(float)
        x[hour, 1] = t % 3600000
        assert np.isfinite(x[hour]).all() and (np.abs(x[hour, 0]) < 1).all()
    return x.reshape(-1, 24, 2)


def build(kind, until=None):
    z, _ = calendar()
    group = z.groupby(["symbol", "month"], sort=True)
    out = {k: panel(k, "w+") for k in KINDS[kind]}
    f = panel("flow") if kind == "m5" else None
    data = []
    for i, ((identity, month), g) in enumerate(group):
        if until and month > until:
            continue
        sym = pair(identity)
        rows = g.index.values
        j = g.date.dt.day.values - 1
        stat = {}
        if kind == "fund":
            v = funding(sym, month)[j]
            out["fund"][rows] = v
            missing = np.isnan(v[:, :, 0]).all(1).astype(int)
            stat["rows"] = int(np.isfinite(v[:, :, 0]).sum())
        else:
            a, stat = raw_bars(kind, sym, month)
            v = a[j]
            missing = np.isnan(v[:, :, 0]).sum(1)
            if kind == "m1":
                micro, flow, step = minute_to_five(v)
                out["minute"][rows] = micro
                out["flow"][rows] = flow
                out["step"][rows, 0] = step
                stat["idle_active"] = int((v[g["rank"].values > 0, :, 4] == 0).sum())
            elif kind == "m5":
                vals = reconcile(f[rows], v)
                out["conflict"][rows] = vals
                stat["bad5_active"] = int((vals[g["rank"].values > 0] == 1).sum())
            elif kind == "mark":
                out["mark"][rows] = v[:, :, :4]
            elif kind == "premium":
                out["premium"][rows] = v[:, :, 3]
        data.append(
            dict(
                identity=identity,
                month=month,
                active=int((g["rank"] > 0).sum()),
                missing_active=int(missing[g["rank"].values > 0].sum()),
                **stat,
            )
        )
        if (i + 1) % 500 == 0:
            print(kind, i + 1, flush=True)
    for a in out.values():
        a.flush()
    stats = pd.DataFrame(data)
    stats.to_csv(CACHE / f"quality_{kind}.csv", index=False)
    print(kind, stats.sum(numeric_only=True).to_dict(), flush=True)
    return stats


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parts", nargs="+", choices=["m1", "mark", "m5", "premium", "fund"])
    for part in p.parse_args().parts:
        build(part)
