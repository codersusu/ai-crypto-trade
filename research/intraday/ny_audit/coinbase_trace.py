"""Trace the propagation of Coinbase data changes into rolling selections."""

import hashlib
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from common import T, SRC, CACHE, csv, get, cache_bytes
from offline import stamp
from coinbase_minutes import ROOT
from ridge import load, walk
from baselines import orders
from performance import decisions
from opportunities import within
from sim import Market, run, stats


def inspect(job):
    day, s, interval = job
    t = stamp(day, 10) // 1000
    url = (
        f"{ROOT}{s}-USD/candles?granularity={interval}&start={t - 3600}&end={t + 1800}"
    )
    path = CACHE / "coinbase_trace" / f"{day}_{s}_{interval}.json"
    if path.exists():
        b = path.read_bytes()
    else:
        b = get(url)
        assert isinstance(json.loads(b), list)
        time.sleep(0.35)
        cache_bytes(path, b)
    arr = json.loads(b)
    rows = [r for r in arr if t - 1800 <= r[0] < t]
    assert len(rows) == len(set(r[0] for r in rows)) and all(
        (r[0] - t) % interval == 0 and r[5] >= 0 for r in rows
    )
    missing = sorted(set(range(t - 1800, t, interval)) - set(r[0] for r in rows))
    return dict(
        date=day,
        asset=s,
        step=interval,
        returned=len(arr),
        observed=len(rows),
        gaps="|".join(str((v - t) // 60) for v in missing),
        volume=math.fsum(r[5] for r in rows),
        first=math.fsum(r[5] for r in rows if r[0] < t - 900),
        second=math.fsum(r[5] for r in rows if r[0] >= t - 900),
        sha256=hashlib.sha256(b).hexdigest(),
        url=url,
    )


def confirm(days):
    changes = days[(~days.complete) | (days.difference.abs() > 1e-8)]
    flipped = pd.read_csv(T / "coinbase_minutes.csv.gz").query("flip")
    checks = sorted(
        set((v.date, v.asset) for x in [changes, flipped] for v in x.itertuples())
    )
    jobs = [(d, s, n) for d, s in checks for n in [60, 300, 900]]
    with ThreadPoolExecutor(2) as pool:
        a = pd.DataFrame(list(pool.map(inspect, jobs)))
    mult = a.pivot(index=["date", "asset"], values="volume", columns="step")
    z = (
        days.set_index(["date", "asset"])
        .loc[mult.index, ["volume1", "volume15", "complete", "vol0", "vol1"]]
        .copy()
    )
    for k in (60, 300, 900):
        z[f"padded_{k}"] = mult[k]
    z["matches_60"] = (z.padded_60 - z.vol0 - z.vol1).abs() < 1e-8
    z["matches_900"] = (z.padded_900 - z.volume15).abs() < 1e-8
    z["five_matches_1"] = (z.padded_300 - z.padded_60).abs() < 1e-8
    z["five_matches_15"] = (z.padded_300 - z.padded_900).abs() < 1e-8
    csv(a, "coinbase_trace.csv", SRC)
    csv(z.reset_index(), "coinbase_conflicts.csv")
    print(z.iloc[:4].to_string(), flush=True)
    print(z.iloc[:, -4:].sum(), flush=True)


def propagate(data):
    x, y = load()
    d = decisions()
    market = Market("gaps")
    sample = data.sort_values(["asset", "date"]).copy()

    def med(v):
        return v.groupby(sample.asset).transform(
            lambda g: g.shift(1).rolling(20, min_periods=1).median()
        )

    base = sample.volume15
    minute = sample.volume1
    gap = base.where(sample.complete)
    full = minute.where(sample.complete, base)
    conditions = {
        "base": (base, base),
        "only_incomplete": (gap, gap),
        "only_gaps_numerator": (gap, base),
        "only_gaps_denominator": (base, gap),
        "only_complete": (full, full),
        "only_20230802": (
            full.where((sample.date == "2023-08-02") & (sample.asset == "ETH"), base),
        )
        * 2,
        "minute_numerator": (minute, base),
        "minute_denominator": (base, minute),
        "minute": (minute, minute),
    }
    outcomes = []
    scores = []
    for method, (num, hist) in conditions.items():
        v = sample[["asset", "date"]].assign(value=num / med(hist))
        value = (
            x[["asset", "date"]]
            .merge(v, how="left", validate="one_to_one", on=["asset", "date"])
            .value
        )
        if method == "base":
            np.testing.assert_allclose(value, x.cb20, atol=1e-10, equal_nan=True)
        changed = ~np.isclose(value, x.cb20, rtol=0, atol=1e-10, equal_nan=True)
        conf = x.assign(cb20=value)
        pred = walk(conf, y, "M2")[0]
        if method == "base":
            np.testing.assert_allclose(pred, d.M2_bp, equal_nan=True, atol=1e-8)
        month = "2024-01-12"
        idx = x.date == month
        recalculated = d.assign(accept=pred > 0, M2_bp=pred)
        z = x[["asset", "date", "cb20"]].assign(
            value=value,
            changed=changed,
            method=method,
            original=d.M2_bp,
            new_bp=pred,
            flip=(pred > 0) != d.accept,
        )
        scores.append(
            z[changed | (z.new_bp - z.original).abs().gt(1e-8) | idx | z.flip]
        )
        subset = recalculated[within(d, "test")]
        t, _ = run(market, orders(subset, "M2_8"), risk=True)
        early = (x.date < "2024-01-01") & (x.date >= "2022-01-01")
        outcomes.append(
            dict(
                method=method,
                changed_inputs=changed.sum(),
                changed_202401_train=int((early & changed).sum()),
                score_jan12=float(pred[idx][0]),
                flips=int(z.flip.sum()),
                days_flipped="|".join(x.loc[z.flip, "date"]),
                **stats(t, "test"),
            )
        )
    a = pd.DataFrame(outcomes)
    print(
        a[
            [
                "method",
                "changed_inputs",
                "changed_202401_train",
                "score_jan12",
                "flips",
                "days_flipped",
                "net",
            ]
        ].to_string(index=False),
        flush=True,
    )
    csv(a, "coinbase_trace.csv")
    csv(pd.concat(scores, ignore_index=True), "coinbase_trace_scores.csv.gz")


if __name__ == "__main__":
    days = pd.read_csv(SRC / "coinbase_minutes.csv.gz", float_precision="round_trip")
    propagate(days)
    confirm(days)
