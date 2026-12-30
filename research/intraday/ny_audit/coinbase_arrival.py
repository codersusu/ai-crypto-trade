"""Observe Coinbase prints independently by exchange and vendor receipt time.

Keep only aggregate measures, URLs and input digests. The observed subscriber
is not an exchange REST timestamp or the timestamp of a hypothetical trader.
"""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
import math
import numpy as np
import pandas as pd
from common import T, SRC, CACHE, csv, get, cache_bytes
from offline import stamp

WAIT = [0, 500, 5000, 30000, 60000]
BASE = "https://datasets.tardis.dev/v1/coinbase/trades/"


def measure(frame, dec):
    work = frame[(frame.timestamp >= dec - 1800000000) & (frame.timestamp < dec)]
    assert len(work) and np.isfinite(work.amount).all() and (work.amount > 0).all()
    # Do not silently deduplicate or fill any gap.
    ids = work.id.dropna().to_numpy(np.int64)
    unique = np.unique(ids)
    dy = (work.local_timestamp - work.timestamp) / 1000
    z = dict(
        n=len(work),
        start_us=int(work.timestamp.min()),
        end_us=int(work.timestamp.max()),
        max_local_us=int(work.local_timestamp.max()),
        missing_id=int(len(work) - len(ids)),
        duplicate=int(len(ids) - len(unique)),
        absent=int(unique[-1] - unique[0] + 1 - len(unique)) if len(unique) else None,
        negative=int((dy < 0).sum()),
        reverse=int((work.timestamp.diff() < 0).sum()),
        median_ms=float(dy.median()),
        p99_ms=float(dy.quantile(0.99)),
        max_ms=float(dy.max()),
        volume=math.fsum(work.amount),
        last_ms=(int(work.local_timestamp.max()) - dec) / 1000,
    )
    for k in WAIT:
        available = work.local_timestamp <= dec + k * 1000
        z["missing_" + str(k)] = int((~available).sum())
        z["volume_" + str(k)] = math.fsum(work.amount[available])
    return z


def fetch(row):
    d, s = row.date, row.asset
    url = f"{BASE}{d.replace('-', '/')}/{s}-USD.csv.gz"
    cache = CACHE / "coinbase_arrival" / f"{s}_{d}.json"
    dec = stamp(d, 10) * 1000
    if cache.exists():
        a = json.loads(cache.read_bytes())
        assert a["url"] == url and a["decision_us"] == dec and a["method"] == 1
        return a
    z = get(url, timeout=120)
    data = pd.read_csv(
        io.BytesIO(z),
        compression="gzip",
        usecols=["timestamp", "local_timestamp", "id", "amount"],
        dtype={
            "timestamp": "int64",
            "local_timestamp": "int64",
            "id": "Int64",
            "amount": "float64",
        },
        float_precision="round_trip",
    )
    result = dict(
        method=1,
        date=d,
        asset=s,
        url=url,
        sha256=hashlib.sha256(z).hexdigest(),
        bytes=len(z),
        records=len(data),
        decision_us=dec,
        **measure(data, dec),
    )
    cache_bytes(cache, json.dumps(result, sort_keys=False, allow_nan=False).encode())
    print(d, s, result["n"], result["last_ms"], flush=True)
    return result


def normalized(x, r):
    if not np.isfinite(x):
        return 0
    return (
        np.clip((x - r["mean"]) / r.sd, -r.clip_value, r.clip_value)
        if r.sd > 1e-14
        else 0
    )


def analyze(days, arrival):
    cal = pd.read_csv(T / "predictions_gaps.csv.gz", float_precision="round_trip")
    coeff = pd.read_csv(T / "coefficients_gaps.csv.gz", float_precision="round_trip")
    cb = coeff[(coeff.model == "M2") & (coeff.feature == "cb20")].rename(
        columns={"clip": "clip_value"}
    )
    base = days[["date", "asset", "cb_open_0", "cb_mult_0"]]
    a = arrival.drop(columns=["sha256", "url"]).merge(
        base, on=["date", "asset"], validate="one_to_one"
    )
    a = a.merge(
        cal[["date", "asset", "M2_bp"]].assign(signal=True),
        how="left",
        on=["date", "asset"],
        validate="one_to_one",
    )
    a["diff"] = a.volume - a.cb_open_0
    a["signal"] = a.signal.eq(True)
    rows = []
    for _, q in a.iterrows():
        if not np.isfinite(q.M2_bp):
            continue
        r = cb[cb.month == q.date[:7]].iloc[0]
        assert q.cb_open_0 > 0 and q.cb_mult_0 > 0
        initial = normalized(q.cb_mult_0, r)
        med = q.cb_open_0 / q.cb_mult_0
        for k in WAIT + ["all"]:
            vol = q.volume if k == "all" else q["volume_" + str(k)]
            score = q.M2_bp + r.beta * (normalized(vol / med, r) - initial)
            rows.append(
                dict(
                    date=q.date,
                    asset=q.asset,
                    wait=str(k),
                    base_volume=q.cb_open_0,
                    alternative=vol,
                    median20=med,
                    old_bp=q.M2_bp,
                    new_bp=score,
                    delta=score - q.M2_bp,
                    changed=(q.M2_bp > 0) != (score > 0),
                )
            )
    z = pd.DataFrame(rows)
    print(
        "sample",
        len(a),
        "n",
        a.n.sum(),
        "signals",
        a.signal.sum(),
        "candle difference",
        (a["diff"].abs() > 1e-8).sum(),
        a["diff"].abs().max(),
        "duplicate",
        a.duplicate.sum(),
        "missing",
        a.absent.sum(),
        flush=True,
    )
    for k in WAIT:
        v = a["missing_" + str(k)]
        print(
            k,
            (v > 0).sum(),
            v.sum(),
            "max fraction",
            (1 - a["volume_" + str(k)] / a.volume).max(),
            flush=True,
        )
    print(z.groupby("wait").agg({"delta": ["min", "max", "count"], "changed": "sum"}))
    csv(a, "coinbase_arrival.csv")
    csv(z, "coinbase_scores.csv")


def main():
    x = pd.read_csv(T / "daily_gaps.csv.gz", float_precision="round_trip")
    sample = x[(x.date >= "2021-01-01") & x.date.str.endswith("-01")].sort_values(
        ["date", "asset"]
    )
    with ThreadPoolExecutor(2) as pool:
        a = pd.DataFrame(list(pool.map(fetch, sample.itertuples())))
    csv(a, "coinbase_arrival.csv", SRC)
    analyze(x, a)


if __name__ == "__main__":
    main()
