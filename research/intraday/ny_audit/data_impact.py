"""Outcome sensitivity to disputed observations and input availability.

Only replace the specific decision/holding windows which were independently
replayed from daily trade files. Selection of these cases is retrospective.
Do not infer that the corrected candles were seen by a live client.
"""

import io
import json
import hashlib
import zipfile
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.csv as pac
from common import T, SRC, CACHE, MAJORS, ms, csv, get, cache_bytes
from vision import COLUMNS
from prints import paths, unpack
from sim import Market, when, run, stats
from features import Inputs, histories, construct
from ridge import load, walk
from baselines import orders, raw_labels
from opportunities import raw, calendar, within
from performance import CORE, decisions


def unusual(d):
    rec, _ = paths(d)
    m = json.loads(rec.read_bytes())
    if not (m["reversed"] or m["duplicates"] or m["backward"]):
        return []
    file = CACHE / ("odd_" + d.date + ".json")
    if file.exists():
        return json.loads(file.read_bytes())
    body = get(m["url"], timeout=160)
    assert hashlib.sha256(body).hexdigest() == m["sha256"]
    ids = []
    stamps = []
    with zipfile.ZipFile(io.BytesIO(body)) as z:
        with z.open(z.namelist()[0]) as data:
            for batch in pac.open_csv(
                data,
                read_options=pac.ReadOptions(use_threads=False, block_size=1 << 22),
                convert_options=pac.ConvertOptions(
                    include_columns=["id", "time"],
                    column_types={"id": pa.int64(), "time": pa.int64()},
                ),
            ):
                ids.append(batch.column(0).to_numpy())
                stamps.append(batch.column(1).to_numpy())
    i = np.concatenate(ids)
    ts = np.concatenate(stamps)
    index = np.flatnonzero((np.diff(i) <= 0) | (np.diff(ts) < 0)) + 1
    assert len(index)
    rows = []
    for j in index:
        for loc in (j - 1, j):
            rows.append(
                dict(
                    date=d.date,
                    asset=d.asset,
                    line=int(loc + 1),
                    trade=int(i[loc]),
                    time_ms=int(ts[loc]),
                    offset_ms=int(ts[loc] - when(d.t)),
                )
            )
    cache_bytes(file, json.dumps(rows).encode())
    return rows


def amend(m, x):
    before = pd.read_csv(T / "calendar.csv.gz", float_precision="round_trip")
    orig = before[before.signal & (before.date >= "2021-01-01")]
    assert orig.date.tolist() == x.date.tolist()
    changes = []
    outliers = []
    for s in MAJORS:
        m.bars[s] = {c: m.bars[s][c].copy() for c in COLUMNS}
    for r in x.itertuples():
        outliers += unusual(r)
        _, k = unpack(paths(r)[1])
        a = m.bars[r.asset]
        center = (when(r.t) - ms(r.date)) // 60000
        start, stop = r.t - 35, r.t + 487
        z = k[center - 35 : center + 487]
        old = np.column_stack([a[h][start:stop] for h in COLUMNS])
        flag = (z[:, 4] > 0) & ~np.isclose(old, z, atol=1e-7, rtol=1e-8).all(axis=1)
        for j in np.flatnonzero(flag):
            i = j + start
            item = dict(date=r.date, asset=r.asset, offset=i - r.t, time_ms=when(i))
            for col in COLUMNS:
                item["old_" + col] = a[col][i]
                a[col][i] = z[j, COLUMNS.index(col)]
                item["new_" + col] = a[col][i]
            changes.append(item)
        assert abs(a["c"][r.t - 1] / a["c"][r.t - 31] - 1 - r.r) < 1e-10
    q = pd.DataFrame(outliers).drop_duplicates()
    assert ((q.offset_ms < -2100000) | (q.offset_ms >= 487 * 60000)).all()
    csv(q, "print_anomalies.csv", SRC)
    csv(changes, "changed_candles.csv")
    print("amended", len(changes), len(q), flush=True)


def evaluate(m, d, x, y, mode):
    a = walk(x, y, "M2")[0]
    b = walk(x, y, "F")[0]
    new = d.assign(accept=a > 0, F=b > 0, dual=y.dual)
    changes = d[["date", "asset", "side"]].copy()
    changes["method"] = mode
    changes["old_M2"] = d.M2_bp
    changes["new_M2"] = a
    changes["old_F"] = d.F_bp
    changes["new_F"] = b
    changes["old_dual"] = d.dual
    changes["new_dual"] = y.dual
    results = []
    for span in ("test", "test_early", "late"):
        take = within(d, span)
        old = d[take]
        now = new[take]
        for rule in CORE:
            t, _ = run(m, orders(now, rule), risk=True)
            data = stats(t, span)
            results.append(
                dict(
                    method=mode,
                    period=span,
                    rule=rule,
                    entry_flips=(old.accept != now.accept).sum(),
                    F_flips=(old.F != now.F).sum(),
                    dual_flips=(old.dual != now.dual).sum(),
                    **data,
                )
            )
    return changes, results


def main():
    m = Market("gaps")
    x, y = load()
    d = decisions()
    revisions = []
    outcomes = []
    for name in (
        "strict_both",
        "delay_both",
        "stale_unpriced",
        "coinbase_is_missing",
        "oi_is_missing",
        "no_macro",
    ):
        # Inference-only feed outage, preserve trained weights.
        z = x.copy()
        if name == "strict_both":
            z["cb20"] = x.cb_mult_15
            z["oi_change"] = x.at_oi_lag30
        elif name == "delay_both":
            z["cb20"] = x.cb_mult_30
            z["oi_change"] = x.at_oi_lag30
        elif name == "stale_unpriced":
            z["cb20"] = np.nan
            z["oi_change"] = np.nan
        elif name == "coinbase_is_missing":
            z["cb20"] = np.nan
        elif name == "oi_is_missing":
            z["oi_change"] = np.nan
        else:
            z["vix"] = np.nan
            z["nasdaq"] = np.nan
        adjusted = freeze(x, y, z)
        revisions.append(
            pd.DataFrame(
                dict(
                    method=name,
                    date=x.date,
                    asset=x.asset,
                    side=x.side,
                    old_M2=d.M2_bp,
                    new_M2=adjusted,
                    old_F=d.F_bp,
                    new_F=d.F_bp,
                    old_dual=d.dual,
                    new_dual=d.dual,
                )
            )
        )
        for span in ("test", "test_early", "late"):
            take = within(d, span)
            sample = d.assign(accept=adjusted > 0)[take]
            for rule in CORE[4:]:
                t, _ = run(m, orders(sample, rule), risk=True)
                outcomes.append(
                    dict(
                        method=name,
                        period=span,
                        rule=rule,
                        entry_flips=(sample.accept != d.loc[take, "accept"]).sum(),
                        F_flips=0,
                        dual_flips=0,
                        **stats(t, span),
                    )
                )
    signals = raw()
    amend(m, signals)
    inputs = Inputs(m)
    y2 = raw_labels(m, signals)
    h = histories(m, calendar(), inputs.cb)
    x2 = construct(m, inputs, h, signals, y2)
    change, values = evaluate(m, d, x2, y2, "observed_windows")
    revisions.append(change)
    outcomes += values
    csv(outcomes, "data_sensitivity.csv")
    csv(pd.concat(revisions), "data_scores.csv.gz")


def freeze(x, y, z):
    from features import M2
    from ridge import bounds, fit

    results = np.full(len(x), np.nan)
    for month in pd.period_range("2023-01", "2026-12", freq="M").astype(str):
        start, asof = bounds(month)
        train = (x.date >= start) & (x.date < month + "-01") & (y.exit_ms_4 < asof)
        test = x.date.str.startswith(month)
        assert train.sum() >= 100
        model = fit("M2", x.loc[train, M2], y.loc[train, "net_bp_4"], names=M2)
        results[test] = model.predict(z.loc[test, M2])
    return results


if __name__ == "__main__":
    main()
