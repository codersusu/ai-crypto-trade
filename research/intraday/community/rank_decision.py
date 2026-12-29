"""The fixed D-2, 90-day title and turnover test for the short December extension.

The symbol universe is the union retained by round nine. No December active-list
filter, private request, or user information is used.
"""

from datetime import date, timedelta
from hashlib import sha256
import json
import time
from urllib.parse import urlencode
import urllib.request
import urllib.error
import numpy as np
import pandas as pd

from public_data import T, SRC, CACHE
from quotes import V1, epoch_ms
from market import csv

BASE = "https://fapi.binance.com/fapi/v1/"
HOME = CACHE / "rank_dec"
DAY = 86_400_000
ORIGIN = date(2026, 8, 31)
EARLY = date(2026, 11, 30)
START = date(2026, 12, 1)
STOP = date(2026, 12, 28)
FUNDING = EARLY - timedelta(days=8)
DATES = pd.date_range(ORIGIN, STOP, inclusive="left")
KEYS = pd.date_range(EARLY, STOP, inclusive="left")
DIGITS = (6, 18, 36)
MISSING = (-1121, -1122, -4141)
assert EARLY - ORIGIN == timedelta(days=91)


def universe():
    table = pd.read_csv(V1 / "sources/catalog_pairs.csv", keep_default_na=False)
    members = table.loc[table.frozen == 1, "symbol"].tolist()
    assert len(set(members)) == len(members) == 682
    assert all(s.endswith("USDT") and s.isalnum() for s in members)
    return sorted(members)


def request(s, route, params):
    HOME.mkdir(exist_ok=True, parents=True)
    url = BASE + route + "?" + urlencode(dict(symbol=s, **params))
    key = sha256(url.encode()).hexdigest()[:16]
    target = HOME / (key + ".json")
    if target.is_file():
        value = target.read_bytes()
    else:
        for i in range(4):
            try:
                with urllib.request.urlopen(url, timeout=18) as res:
                    value = res.read()
                    used = int(res.headers.get("x-mbx-used-weight-1m", 0))
                json.loads(value)
                target.write_bytes(value)
                if used > 1500:
                    raise RuntimeError("Approaching public request weight limit")
                break
            except urllib.error.HTTPError as ex:
                if ex.code == 400:
                    value = ex.read()
                    print("unavailable daily or funding",s,route,value[:170],flush=True)
                    if json.loads(value).get("code") in MISSING:
                        target.write_bytes(value)
                        break
                if ex.code < 500 or i >= 3:
                    raise
            except (OSError, ValueError):
                if i >= 3:
                    raise
            time.sleep(2**i)
        time.sleep(0.105 if route == "klines" else 0.45)
    data = json.loads(value)
    status = "ok"
    if isinstance(data, dict):
        assert data["code"] in MISSING
        status = str(data["code"])
        data = []
    assert isinstance(data, list) and len(data) < params["limit"]
    doc = dict(
        symbol=s,
        kind=route,
        status=status,
        count=len(data),
        url=url,
        bytes=len(value),
        sha256=sha256(value).hexdigest(),
    )
    return data, doc


def days(s):
    rows, rec = request(
        s,
        "klines",
        dict(
            interval="1d",
            startTime=epoch_ms(ORIGIN),
            endTime=epoch_ms(STOP) - 1,
            limit=125,
        ),
    )
    matrix = np.full((len(DATES), 3), np.nan)
    last = -1
    bad = 0
    for r in rows:
        t = int(r[0])
        i = (t - epoch_ms(ORIGIN)) // DAY
        assert t % DAY == 0 and 0 <= i < len(DATES) and i > last
        last = i
        o, h, low, c = map(float, r[1:5])
        q, n, b = float(r[7]), int(r[8]), float(r[10])
        if (
            int(r[6]) != t + DAY - 1
            or not 0 < low <= min(o, c) <= max(o, c) <= h
            or not 0 <= b <= q
            or n < 0
            or not np.isfinite([o, h, low, c, q, b]).all()
        ):
            bad += 1
            continue
        matrix[i] = c, q, b
    return matrix, rec | {"invalid": bad}


def settlements(s):
    rows, rec = request(
        s,
        "fundingRate",
        dict(startTime=epoch_ms(FUNDING), endTime=epoch_ms(STOP) - 1, limit=1000),
    )
    paid = np.zeros(len(DATES), dtype=bool)
    times = set()
    for r in rows:
        t = int(r["fundingTime"])
        assert (
            r["symbol"] == s
            and epoch_ms(FUNDING) <= t < epoch_ms(STOP)
            and t not in times
        )
        assert np.isfinite(float(r["fundingRate"]))
        times.add(t)
        paid[(t - epoch_ms(ORIGIN)) // DAY] = True
    return paid, rec | {"invalid": 0}


def screen(panel):
    c, q, b = [
        pd.DataFrame({s: x[:, j] for s, x in panel.items()}, index=DATES)
        for j in range(3)
    ]
    valid = (q.gt(0) & b.ge(0) & b.le(q)).rolling(14).sum().eq(14)
    old = c.notna().rolling(90).sum().eq(90)
    turn = q.rolling(30).median()
    daily = q.ge(1.25e6)
    return turn.where(old & valid & daily & turn.ge(5e6)).shift(2).loc[KEYS]


def choose(ordered, paid):
    rows = []
    for day, amounts in ordered.iterrows():
        prior = day - pd.Timedelta(days=2)
        valid = amounts.dropna().sort_values(ascending=False, kind="stable")
        count = 0
        for i, (s, amt) in enumerate(valid.items(), 1):
            if s not in paid:
                break
            j = DATES.get_loc(prior)
            eligible = paid[s][j - 6 : j + 1].all()
            count += int(eligible)
            rows.append(
                dict(
                    execution=day.date(),
                    asof=prior.date(),
                    symbol=s,
                    pre=i,
                    median30=amt,
                    qualified=int(eligible),
                    rank=count if eligible else 0,
                )
            )
            if count >= 36:
                break
        if count < 36:
            return pd.DataFrame(), False
    return pd.DataFrame(rows), True


def main():
    members = universe()
    inputs = {}
    registry = []
    for i, s in enumerate(members, 1):
        inputs[s], doc = days(s)
        registry.append(doc)
        if i % 50 == 0 or i in (1, 10, len(members)):
            print("daily", i, s, doc["status"], doc["count"], flush=True)
    screen_grid = screen(inputs)
    # Only contracts which can outrank the 36th eligible instrument at a point in time.
    all_funding = {}
    for depth in (60, 120, len(members)):
        pool = {
            s
            for _, row in screen_grid.iterrows()
            for s in row.dropna()
            .sort_values(ascending=False, kind="stable")
            .head(depth)
            .index
        }
        print("funding candidates", len(pool), flush=True)
        for i, s in enumerate(sorted(pool - set(all_funding)), 1):
            all_funding[s], doc = settlements(s)
            registry.append(doc)
            if i % 20 == 0 or i == len(pool):
                print("funding", i, s, doc["count"], flush=True)
        selected, ok = choose(screen_grid, all_funding)
        if ok:
            break
    assert ok
    baseline = pd.read_csv(
        V1.parents[1] / "results/round9/admissions.csv.gz", keep_default_na=False
    )
    former = baseline[
        (baseline.execution == str(EARLY)) & (baseline["rank"] <= 36)
    ].copy()
    former["previous_pair"] = former.symbol.str.rstrip("@") + "USDT"
    test = selected[(selected.execution == EARLY) & (selected["rank"] > 0)].merge(
        former[["rank", "median30", "previous_pair"]],
        on="rank",
        suffixes=("", "_frozen"),
        validate="1:1",
    )
    assert len(test) == 36
    test["same_pair"] = test.symbol == test.previous_pair
    test["ratio_bp"] = (test.median30 / test.median30_frozen - 1) * 10000
    print("Nov30", int(test.same_pair.sum()), test.ratio_bp.abs().max(), flush=True)
    print(
        "bad or short",
        sum(r["status"] != "ok" for r in registry),
        sum(r["invalid"] for r in registry),
        flush=True,
    )
    out = selected[(selected.execution >= START) & selected["rank"].isin(DIGITS)]
    assert len(out) == 81 and out.groupby("execution").size().eq(3).all()
    print("selected", len(out), out.symbol.nunique(), flush=True)
    csv(pd.DataFrame(registry), SRC / "rank_dec_candidates.csv.gz")
    csv(test, T / "rank_dec_alignment.csv")
    csv(selected, T / "rank_dec_admit.csv.gz")


if __name__ == "__main__":
    main()
