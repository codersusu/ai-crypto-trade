"""One-way build: audited R12 market arrays -> live warm-up and locked diagnostics.

Run from repository root with the archived R11b and R12 inputs. Production never
imports this file or the research engine. Outputs do not contain historical trades.
"""

import argparse
import gzip
import json
import sys
from collections import defaultdict

import numpy as np
from plan12 import FROZEN, IN, ROOT, Day, load, sha

sys.path.insert(0, str(ROOT))
from paper import BOOKS, DAY, VERSION
from paper.alpha import CARRY_LIMITS, METRICS, WINDOWS, mature, window
from paper.strategy import advance, initial


def percentiles(values):
    return dict(zip(["p10", "p50", "p90"], np.quantile(values, [0.1, 0.5, 0.9]).tolist(), strict=True))


def calibrate(rows):
    result = {}
    for (group, h), series in rows.items():
        for n in WINDOWS:
            bins = []
            for j in range(n, len(series) + 1):
                sample = window(series[j - n : j], series[j - 1]["day"], n)
                if sample["ready"]:
                    bins.append(sample)
            ref = {k: percentiles([r[k] for r in bins]) for k in METRICS}
            result[f"{group}/{h}/{n}"] = dict(**ref, windows=len(bins))
    return result


def build(m, plans, info):
    st = initial()
    v = m.pay
    hot = np.zeros(m.shape, bool)
    ok = np.abs(v.rate) >= 0.001 * v.interval / 8
    hot[v.day[ok], v.asset[ok]] = True
    when = np.full(m.shape, -1, dtype="i8")
    np.maximum.at(when, (v.day, v.asset), v.hour)
    days = m.date.to_numpy().astype("datetime64[D]").astype("i8") * DAY
    codes = [str(x) + "USDT" for x in m.symbols]
    by_pool = defaultdict(list)
    tail = {}
    first = {}
    last = {}
    maxerr = 0.0
    checked = 0
    prev = None
    for d, ts in enumerate(days.tolist()):
        rows = {}
        for j in np.flatnonzero(m.valid[d]):
            k = codes[j]
            if d == 0 or not m.valid[d - 1, j]:
                first[k], last[k] = ts, None
            if when[d, j] >= 0:
                last[k] = ts + int(when[d, j]) * 3600
            rows[k] = (
                float(m.close[d, j]),
                float(m.quote[d, j]),
                float(m.taker[d, j]),
                int(m.paid[d, j]) + int(hot[d, j]),
                first[k],
                last[k],
            )
        a = advance(st, ts, rows)
        if m.start <= d + 2 < m.t:
            for name in BOOKS:
                ix, wt = plans[name]
                expected = {
                    codes[j]: float(t) for j, t in zip(ix[d + 2], wt[d + 2], strict=True) if j >= 0
                }
                w = a["targets"][name]
                fail = {
                    k: (w.get(k), expected.get(k))
                    for k in set(w) | set(expected)
                    if abs(w.get(k, 0.0) - expected.get(k, 0.0)) > 2e-10
                }
                assert not fail, (name, m.date[d], fail)
                maxerr = max([maxerr] + [abs(t - expected.get(k, 0.0)) for k, t in w.items()])
                checked += 1
            assert a["strong"] == info["C_strong"].iloc[d], m.date[d]
            for field, column in (("strength", "C"), ("prior", "C_prior")):
                val = info[column].iloc[d]
                assert (a[field] is None and np.isnan(val)) or abs(a[field] - val) < 2e-10, (
                    m.date[d],
                    field,
                )
        if d >= m.start:
            assert prev is not None and prev["day"] == ts - 2 * DAY
            # 02 UTC hourly VWAP is observed only at 03. Cover older members
            # even if they have since left the pool.
            entry = {codes[j]: float(m.tape[m.addr[d, j], 2]) for j in np.flatnonzero(m.valid[d])}
            cohort = dict(
                groups=prev["groups"],
                closes=prev["closes"],
                listings=first.copy(),
                entry={
                    k: p
                    for k, p in entry.items()
                    if p > 0 and prev["listings"].get(k, first[k]) == first[k]
                },
            )
            for row in mature(ts, cohort, tail):
                by_pool[row["pool"], row["h"]].append(row)
            tail[ts] = cohort
            tail.pop(ts - 7 * DAY, None)
        prev = st["recent"][0]
    assert checked == 6 * 2186
    print("All strategy days", checked, "maximum absolute error", maxerr, flush=True)
    ref = calibrate(by_pool)
    assert len(ref) == 18 and all(x["windows"] > 0 for x in ref.values())
    return dict(
        version=VERSION,
        state=st,
        alpha=ref,
        calendar=sha(IN / "calendar.npz"),
        plan=sha(FROZEN),
        first="2021-01-01",
        last=str(m.date[-1].date()),
    )


def ledger():
    """Compare every order, EOD NAV and independent cash identity with R12 C++."""
    import pandas as pd
    from margin12 import Engine, X

    from paper.ledger import book, funding, orders, settle, snapshot, target, trade

    original = Engine()
    m = original.m
    h = original.h
    actual = pd.read_csv(ROOT / "results/round12/nav.csv.gz", float_precision="round_trip")
    rules = {
        k: {"step": float(r[1]), "min": float(r[0]), "max": float(r[2]), "id": k}
        for k, r in enumerate(m.rule)
    }
    payments = defaultdict(dict)
    for d, hour, j, rate, px in zip(
        m.pay.day, m.pay.hour, m.pay.asset, m.pay.rate, m.pay.settle, strict=True
    ):
        payments[int(d) * 24 + int(hour)][int(j)] = (float(rate), float(px))
    total, nsettled = 0, 0
    for name in BOOKS:
        ref = original.run(name, trace=True)
        nav = actual[(actual["name"] == name) & (actual.period == "whole")].sort_values("day")
        assert len(nav) == m.t - m.start == 2186 and not ref.stop
        ix, wt = original.plans[name]
        b = book()
        path, log = [], []

        def record(ev, side, diff, px, log=log, b=b):
            log.append(
                (
                    ev["ts"],
                    ev["symbol"],
                    ev["before"],
                    ev["units"],
                    ev["after"],
                    ev["price"],
                    ev["fee"],
                    side,
                    diff,
                    px,
                    b["cash"],
                )
            )

        for d in range(m.start, m.t):
            where = m.addr[d]
            for k in sorted(list(b["qty"])):
                if where[k] < 0:
                    u, px = b["qty"][k], float(m.mark[d - 1, k])
                    e = trade(b, k, -u, px, 0.05 * abs(u * px), rules[k]["step"], k, 24 * d, "terminal")
                    record(e, 2, -u, px)
            weights = {
                int(k): float(w) for k, w in zip(ix[d], wt[d], strict=True) if k >= 0 and where[k] >= 0
            }
            keys = weights.keys() | b["qty"].keys()
            opens = {k: float(m.open[d, k]) for k in keys}
            adv = {k: float(m.adv[d, k]) for k in keys}
            spent = {}
            for hh in range(24):
                t = 24 * d + hh
                rates = payments.get(t, {})
                for k in sorted(rates.keys() & b["qty"].keys()):
                    funding(b, k, *rates[k], t)
                    nsettled += 1
                if hh == 0:
                    goal = target(b, weights, opens)
                if hh not in (1, 2):
                    continue
                batch = orders(name, b, goal, opens, adv, rules, spent, "cut" if hh == 1 else "add")
                for o in batch:
                    addr = where[o["symbol"]]
                    price, size = float(h.px[addr, hh]), float(h.cap[addr, hh])
                    ev, _reason = settle(b, o, price, size, t, spent)
                    if ev:
                        record(ev, hh - 1, o["diff"], o["ref"])
            marks = {k: float(m.mark[d, k]) for k in b["qty"]}
            path.append(snapshot(b, marks)["nav"])
        a = np.asarray(log)
        assert a.shape == ref.trades.shape, (name, a.shape, ref.trades.shape, X)
        np.testing.assert_allclose(a, ref.trades, atol=1e-7, rtol=1e-11)
        delta = np.max(np.abs(np.asarray(path) - nav.nav.to_numpy()))
        assert delta < 1e-7, (name, delta)
        total += len(a)
        print(name, "EOD", len(path), "fills", len(a), "max NAV difference", delta, flush=True)
    print("All fills", total, "settlements", nsettled)


def costs():
    """Check monitors against the existing daily income and expense tapes."""
    import pandas as pd

    src = ROOT / "results/round12/nav.csv.gz"
    assert sha(src) == "16c5a736c9037b6928cde957c17dd9558b86c307645d9955e6492920791d5742"
    data = pd.read_csv(src, float_precision="round_trip")
    for k in BOOKS:
        v = data[(data.name == k) & (data.period == "whole")].sort_values("day")
        assert len(v) == 2186 and (np.diff(v.day) == 1).all()
        before = v.nav.shift().fillna(1000).shift(29)
        samples = (v.income.rolling(30).sum() / before, v.fees.rolling(30).sum() / before)
        assert all(x.count() == 2157 for x in samples)
        measured = tuple(
            round(float(x.quantile(p)), 12) for x, p in zip(samples, (0.1, 0.9), strict=True)
        )
        assert measured == CARRY_LIMITS[k], (k, measured)
        print(k, "funding P10, cost P90", measured)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--write-seed", action="store_true")
    parser.add_argument("--ledger", action="store_true")
    parser.add_argument("--costs", action="store_true")
    args = parser.parse_args()
    if args.costs:
        costs()
        return
    if args.ledger:
        ledger()
        return
    m = Day()
    plans, info = load(m)
    print("R12 manifest verified", flush=True)
    built = build(m, plans, info)
    dest = ROOT / "paper" / "seed.json.gz"
    data = json.dumps(built, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    if args.write_seed:
        with dest.open("wb") as file:
            with gzip.GzipFile(filename="", fileobj=file, mode="wb", mtime=0) as f:
                f.write(data)
    else:
        assert gzip.decompress(dest.read_bytes()) == data
    print("Seed", sha(dest), dest.stat().st_size, flush=True)


if __name__ == "__main__":
    main()
