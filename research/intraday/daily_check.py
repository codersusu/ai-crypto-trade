"""Independent daily REST history and conflict audit. Does not rebuild signals."""

import argparse
from hashlib import sha256
import json
import time

import numpy as np
import pandas as pd

from archive import CACHE, SOURCE, TABLE, universe, pair
from catalog import contracts
from external import raw, manifest
from membership import DAYS, GZ, read_log, valid_days, candidates
from panel import DAY
from supplement import query


def collect():
    insiders = set(universe().symbol.map(pair))
    all_pairs = set(contracts().symbol)
    assert insiders.issubset(all_pairs)
    todo = sorted(insiders) + sorted(all_pairs - insiders)
    records = []
    end = DAYS[-1].value // 10**6 + DAY
    for i, sym in enumerate(todo, 1):
        t = DAYS[0].value // 10**6
        while t < end:
            path = f"daily_api/{sym}_{t}_{end}.json"
            hit = (CACHE / path).exists()
            t0 = time.monotonic()
            row = raw((path, query("klines", sym, t, end, "1d")))
            if not hit:
                time.sleep(max(0, 0.65 - (time.monotonic() - t0)))
            records.append(row)
            if not row[2]:
                assert row[1] in ("HTTP400", "HTTP404"), row
                break
            result = json.loads((CACHE / path).read_bytes())
            assert isinstance(result, list) and len(result) <= 1000
            assert all(t <= x[0] < end and len(x) == 12 for x in result)
            if len(result) < 1000:
                break
            t = result[-1][0] + DAY
        if not i % 50 or i in (len(insiders), len(todo)):
            print("daily API", i, len(todo), len(records), flush=True)
            pd.DataFrame(records, columns=["file", "sha256", "bytes", "url"]).to_csv(
                CACHE / "daily_tmp.csv", index=False
            )
    manifest("daily_api", records)


def intraday_keys(flags):
    q = flags.signal.dt.to_period("M")
    first = (flags.signal - pd.Timedelta(days=89)).dt.to_period("M")
    req = set()
    for delta in range(4):
        period = q - delta
        keep = period >= first
        req.update(zip(period[keep].astype(str), flags.pair[keep]))
    return sorted(req)


def get_hours(path=TABLE):
    from catalog import fetch

    flags = pd.read_csv(path / "membership_flags.csv.gz", parse_dates=["signal"])
    fetch("h1", intraday_keys(flags), "check_h1", 4)


def valid_raw(x):
    # Same envelope and time checks as in the ZIP parser. The API has
    # a different transport format and may retain only the latest listing.
    t, o, h, lo, c, v, end, q, n, b, bq = x[:, :11].T
    return (
        np.isfinite(x[:, :11]).all(1)
        & (end == t + DAY - 1)
        & (lo > 0)
        & (h >= np.maximum(o, c))
        & (lo <= np.minimum(o, c))
        & (v >= 0)
        & (q >= 0)
        & (n >= 0)
        & (b >= 0)
        & (bq >= 0)
        & (b <= v + 1e-7)
        & (bq <= q + 1e-5)
        & ((v == 0) == (q == 0))
        & ((n == 0) == (v == 0))
        & (v * lo - 1e-5 <= q)
        & (v * h + 1e-5 >= q)
        & (b * lo - 1e-5 <= bq)
        & (b * h + 1e-5 >= bq)
    )


def api(cols):
    from urllib.parse import parse_qs, urlsplit

    log = pd.read_csv(SOURCE / "daily_api.csv", keep_default_na=False)
    v = np.full((len(DAYS), len(cols), 3), np.nan)
    seen = set()
    bad = []
    for item in log.itertuples():
        s = parse_qs(urlsplit(item.url).query)["symbol"][0]
        seen.add(s)
        if not item.bytes:
            continue
        path = CACHE / item.file
        b = path.read_bytes()
        assert sha256(b).hexdigest() == item.sha256
        data = json.loads(b)
        if not len(data):
            continue
        x = np.asarray(data, dtype=float)
        t = x[:, 0].astype("int64")
        assert (np.diff(t) > 0).all() and (t % DAY == 0).all()
        r = (t - DAYS[0].value // 10**6) // DAY
        c = cols.get_loc(s)
        assert r.min() >= 0 and r.max() < len(DAYS) and np.isnan(v[r, c]).all()
        ok = valid_raw(x)
        if not ok.all():
            bad.extend((s, day) for day in DAYS[r[~ok]])
        v[r[ok], c] = x[ok][:, [7, 10, 4]]
    assert seen == set(cols)
    print("API", len(log), "unavailable", log.bytes.eq(0).sum(), "invalid", len(bad))
    pd.DataFrame(bad, columns=["symbol", "day"]).to_csv(
        TABLE / "daily_api_invalid.csv", index=False
    )
    return v


def hours(cols, flags, full):
    from panel import raw_bars

    h = read_log("check_h1", intraday_keys(flags))
    if full:
        h.to_csv(SOURCE / "daily_hours.csv", index=False)
    v = np.full((len(DAYS), len(cols), 3), np.nan)
    for row in h.itertuples():
        a, log = raw_bars("h1", row.symbol, row.period)
        valid = np.isfinite(a).all((1, 2))
        i = DAYS.get_loc(pd.Timestamp(row.period)) + np.flatnonzero(valid)
        c = cols.get_loc(row.symbol)
        v[i, c, 0] = a[valid, :, 5].sum(1)
        v[i, c, 1] = a[valid, :, 8].sum(1)
        v[i, c, 2] = a[valid, -1, 3]
    return v


def rolling(cube, cols):
    q, b, px = [
        pd.DataFrame(v, index=DAYS, columns=cols) for v in cube.transpose(2, 0, 1)
    ]
    return (q, *valid_days(q, b, px))


def matches(a, values):
    q, flow, old, med = values
    row = DAYS.get_indexer(a.signal)
    col = q.columns.get_indexer(a.pair)
    assert min(row) >= 0 and min(col) >= 0
    m = med.values[row, col]
    eligible = (
        (q.values[row, col] >= 1250000)
        & (m >= 5e6)
        & flow.values[row, col]
        & old.values[row, col]
    )
    same = np.isclose(a.median30.values, m, rtol=1e-8, atol=1.0e-5)
    return m, eligible, same


def dates(a, cols):
    # Each D-2 window is counted as a single union of raw address-days.
    z = np.zeros((len(DAYS), len(cols)), dtype=int)
    r = DAYS.get_indexer(a.signal)
    c = cols.get_indexer(a.pair)
    assert r.min() >= 89 and r.max() + 1 < len(DAYS) and c.min() >= 0
    np.add.at(z, (r - 89, c), 1)
    np.add.at(z, (r + 1, c), -1)
    return z.cumsum(axis=0) > 0


def verify_minutes(a, cols, substitute, full):
    from catalog import fetch
    from panel import raw_bars

    req = sorted(zip(a.day.dt.strftime("%Y-%m-%d"), a.pair))
    fetch("m1", req, "check_minutes", 3)
    info = read_log("check_minutes", req)
    if full:
        info.to_csv(SOURCE / "daily_minutes.csv", index=False)
    obs = []
    for row in a.itertuples():
        p = DAYS.get_loc(row.day)
        j = cols.get_loc(row.pair)
        candles, _ = raw_bars("m1", row.pair, row.day.strftime("%Y-%m-%d"))
        got = int(np.isfinite(candles[0, :, 5]).sum())
        if got == 1440:
            s = candles[0]
            vals = [s[:, 5].sum(), s[:, 8].sum(), s[-1, 3]]
            substitute[p, j] = vals
            obs.append((got, vals[0]))
        else:
            obs.append((got, np.nan))
    a["observed_minutes"], a["minute_sum"] = zip(*obs)
    for k in ("archive", "hourly", "api"):
        if k in a:
            a["minute_agrees_" + k] = np.isclose(
                a.minute_sum, a[k], rtol=1e-8, atol=1e-5
            )
    print(a.filter(like="minute_agrees_").value_counts().to_string(), flush=True)


def check(full=True):
    store = TABLE if full else CACHE
    flags = pd.read_csv(
        store / "membership_flags.csv.gz", parse_dates=["signal", "execution"]
    )
    u = universe()
    u["pair"] = u.symbol.map(pair)
    with np.load(CACHE / f"membership_raw_{full}.npz") as f:
        cols = pd.Index(f["columns"])
        pub = f["cube"]
    h = hours(cols, flags, full)
    need = dates(flags, cols)
    inputs = {"archive": pub, "hourly": h}
    if full:
        direct = api(cols)
        # Compare channels separately. Also audit a fixed REST-first fallback.
        # Neither the logged median nor any return enters this construction.
        both = np.where(np.isfinite(direct[:, :, :1]), direct, pub)
        inputs.update(api=direct, api_zip=both)
    obs = flags[
        [
            "signal",
            "execution",
            "rank",
            "symbol",
            "median30",
            "daily_median",
            "rank_inversion",
        ]
    ].copy()
    counts = []
    for name, cube in inputs.items():
        result = rolling(cube, cols)
        med, eligible, same = matches(flags, result)
        obs[name + "_median"] = med
        obs[name + "_eligible"] = eligible
        obs[name + "_matches"] = same & eligible
        print(name, len(flags), sum(eligible), sum(same & eligible), flush=True)
        for label, sample in [("flagged", flags), ("all", u)]:
            if label == "all" and name == "hourly":
                continue
            m, equal_gate, match = matches(sample, result)
            counts.append(
                dict(
                    source=name,
                    sample=label,
                    observations=len(m),
                    eligible=equal_gate.sum(),
                    median_observed=np.isfinite(m).sum(),
                    median_matches=match.sum(),
                    checked=(match & equal_gate).sum(),
                )
            )
        if name == "api_zip":
            other = candidates(u, *result)
            other.to_csv(store / "challengers_api.csv.gz", compression=GZ, index=False)
            print(
                other.groupby(["in_old_data", "snapshot_type"]).pair.agg(
                    ["nunique", "size"]
                )
            )
    r, c = np.where(need)
    by_day = pd.DataFrame(dict(day=DAYS[r], pair=cols[c]))
    for name, v in inputs.items():
        by_day[name] = v[r, c, 0]
    for name in inputs:
        if name != "archive":
            by_day[name + "_agrees_archive"] = np.isclose(
                by_day[name], by_day.archive, rtol=1e-8, atol=1.0e-5
            )
    if full:
        by_day["hourly_agrees_api"] = np.isclose(
            by_day.hourly, by_day.api, rtol=1e-8, atol=1.0e-5
        )
    disagreement = ~by_day.hourly_agrees_archive
    if full:
        disagreement |= by_day.api.notna() & ~by_day.api_agrees_archive
    anomalies = by_day[disagreement].copy()
    substitute = inputs.get("api_zip", pub).copy()
    verify_minutes(anomalies, cols, substitute, full)
    m, e, v = matches(flags, rolling(substitute, cols))
    obs["minute_median"] = m
    obs["minute_eligible"] = e
    obs["minute_matches"] = e & v
    counts.append(
        dict(
            source="minute_crosscheck",
            sample="flagged",
            observations=len(m),
            eligible=e.sum(),
            median_observed=np.isfinite(m).sum(),
            median_matches=v.sum(),
            checked=(e & v).sum(),
        )
    )
    print(pd.DataFrame(counts).to_string(index=False))
    print("relevant raw dates", len(by_day), "away", len(anomalies), flush=True)
    print(anomalies.isna().sum().to_dict())
    print(anomalies.groupby(anomalies.day).size().nlargest(12))
    pd.DataFrame(counts).to_csv(store / "daily_validation.csv", index=False)
    obs.to_csv(store / "daily_review.csv.gz", compression=GZ, index=False)
    anomalies.to_csv(store / "daily_disagreement.csv.gz", compression=GZ, index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("modes", nargs="+", choices=["collect", "hours", "compare"])
    for mode in p.parse_args().modes:
        {"collect": collect, "hours": get_hours, "compare": check}[mode]()
