"""Reconcile the Coinbase opening-volume feature across exchange bar sizes."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import time

import numpy as np
import pandas as pd

from common import CACHE, T, SRC, get, cache_bytes, csv
from offline import stamp
from features import M2
from ridge import load, walk
from opportunities import within
from sim import Market, run, stats
from baselines import orders
from performance import decisions

ROOT = "https://api.exchange.coinbase.com/products/"


def request(row):
    end = stamp(row.date, 10) // 1000
    start = end - 1800
    url = f"{ROOT}{row.asset}-USD/candles?granularity=60&start={start}&end={end}"
    dest = CACHE / "coinbase_open" / f"{row.asset}_{start}.json"
    if dest.exists():
        body = dest.read_bytes()
    else:
        body = get(url)
        time.sleep(0.39)  # 3 workers, well below the public request limit
        assert isinstance(json.loads(body), list)
        cache_bytes(dest, body)
    raw = json.loads(body)
    assert all(len(v) == 6 for v in raw)
    kept = [v for v in raw if start <= v[0] < end]
    assert all(v[0] % 60 == 0 and math.isfinite(v[5]) and v[5] >= 0 for v in kept)
    unique = len({v[0] for v in kept})
    rev = sum(y[0] >= x[0] for x, y in zip(kept, kept[1:]))
    complete = unique == len(kept) == 30
    bins = [math.fsum(v[5] for v in kept if (v[0] - start) // 900 == i) for i in [0, 1]]
    total = sum(bins) if complete else np.nan
    return dict(
        date=row.date,
        asset=row.asset,
        start_s=start,
        end_s=end,
        returned=len(raw),
        used=len(kept),
        unique=unique,
        reverse=rev,
        complete=complete,
        vol0=bins[0],
        vol1=bins[1],
        volume1=total,
        volume15=row.cb_open_0,
        difference=total - row.cb_open_0,
        partial_difference=sum(bins) - row.cb_open_0,
        sha256=hashlib.sha256(body).hexdigest(),
        url=url,
    )


def fetch():
    x = pd.read_csv(T / "daily_gaps.csv.gz", float_precision="round_trip")
    x = x[x.date >= "2020-12-01"].sort_values(["date", "asset"])
    assert not x.duplicated(["asset", "date"]).any()
    records = []
    with ThreadPoolExecutor(3) as pool:
        for i, out in enumerate(pool.map(request, x.itertuples())):
            records.append(out)
            if i % 200 == 0:
                print(i, len(x), out["date"], out["asset"], flush=True)
    data = pd.DataFrame(records)
    csv(data, "coinbase_minutes.csv.gz", SRC)
    return data


def analyze(data):
    v = data.sort_values(["asset", "date"]).reset_index(drop=True).copy()
    for c in ["volume1", "volume15"]:
        med = v.groupby("asset")[c].transform(
            lambda s: s.shift().rolling(20, min_periods=1).median()
        )
        v["mult_" + c] = v[c] / med
    x, y = load()
    d = decisions()
    z = x[["date", "asset", "cb20"]].merge(
        v, on=["date", "asset"], validate="one_to_one", how="left"
    )
    assert len(z) == len(d) == len(x) and z.url.notna().all()
    np.testing.assert_allclose(z.cb20, z.mult_volume15, atol=1e-10, equal_nan=True)
    assert x.date.equals(d.date) and z.date.equals(x.date)
    s = x.assign(cb20=z.mult_volume1)
    scores = walk(s, y, "M2", features=M2)[0]
    z = z.assign(
        original_bp=d.M2_bp,
        new_bp=scores,
        change=scores - d.M2_bp,
        flip=(scores > 0) != d.accept,
    )
    csv(z.drop(columns=["sha256", "url"]), "coinbase_minutes.csv.gz")
    print(
        "complete",
        v.complete.sum(),
        len(v),
        "differences > 1e-8",
        (v.difference.abs() > 1e-8).sum(),
        "max",
        v.difference.abs().max(),
        "flips",
        z.flip.sum(),
        "max bp",
        z.change.abs().max(),
        flush=True,
    )
    plan = d.assign(accept=scores > 0, M2_bp=scores)
    market = Market("gaps")
    acc = []
    for span in ["test", "test_early", "late", "dec"]:
        part = plan[within(plan, span)]
        for rule in ["M2_4", "M2_7", "M2_8", "M2_dual", "M2_F"]:
            t, _ = run(market, orders(part, rule), risk=True)
            acc.append(
                dict(
                    period=span,
                    rule=rule,
                    switches=z.loc[part.index, "flip"].sum(),
                    **stats(t, span),
                )
            )
    csv(acc, "coinbase_accounts.csv")


if __name__ == "__main__":
    analyze(fetch())
