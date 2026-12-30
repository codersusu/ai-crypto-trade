"""Known-sample neighborhood and calendar falsification checks. No winner chosen."""

import argparse
import numpy as np
import pandas as pd
from common import T, csv, MAJORS
from opportunities import calendar, select, within
from sim import run, stats, Market
from baselines import orders, raw_labels
from features import Inputs, histories, construct
from ridge import walk
from performance import CORE

THRESHOLDS = [0, 30, 45, 60, 75, 90, 120]
CLOCKS = [-60, -30, 0, 30, 60]
PERIODS = ("all", "early", "test", "test_early", "late")


def shift(c, offset):
    out = c.copy()
    if isinstance(offset, int):
        diff = offset
    else:
        diff = int(offset[-2:]) * 60 - c.time_utc.dt.hour * 60
    out["t"] += diff
    out["time_utc"] += pd.to_timedelta(diff, unit="min")
    return out


def compute(m, clock, threshold, look=30, scope="weekday", both=True):
    d = clock[within(clock, "all")].copy()
    t = d.t.to_numpy()
    for s in MAJORS:
        a = m.bars[s]
        b = a["v"][t[:, None] - np.arange(1, max(35, look + 1) + 1)]
        d[s + "_start"] = a["c"][t - look - 1]
        d[s + "_close"] = a["c"][t - 1]
        d[s + "_valid"] = (b > 0).all(1)
        d[s + "_ret"] = d[s + "_close"] / d[s + "_start"] - 1
    if scope == "non_work":
        d["weekday"] = ~d.weekday
    elif scope == "xnys":
        d["weekday"] = d.xnys
    elif scope == "holiday":
        d["weekday"] = d.weekday & ~d.xnys
    elif scope == "everyday":
        d["weekday"] = True
    elif scope in ("dst", "standard"):
        d["weekday"] = d.weekday & (
            d.time_utc.dt.hour == (14 if scope == "dst" else 15)
        )
    else:
        assert scope == "weekday"
    signals = select(d, threshold / 10000, require_both=both)
    return signals[signals.signal].reset_index(drop=True)


def checks(m):
    base = calendar()
    for offset in CLOCKS:
        c = shift(base, offset)
        for k in THRESHOLDS:
            yield ("grid", str(offset), k, 30, "weekday"), compute(m, c, k)
    for offset in [-15, -5, -1, 1, 5, 15, "UTC14", "UTC15"]:
        yield (
            ("near", str(offset), 60, 30, "weekday"),
            compute(m, shift(base, offset), 60),
        )
    for look in [15, 29, 31, 45, 60]:
        yield ("look", "0", 60, look, "weekday"), compute(m, base, 60, look)
    for scope in ["non_work", "xnys", "holiday", "everyday", "dst", "standard"]:
        yield ("calendar", "0", 60, 30, scope), compute(m, base, 60, scope=scope)
    yield ("eligibility", "0", 60, 30, "one_valid"), compute(m, base, 60, both=False)


def raw_grid():
    from mark_check import complete

    m = Market("gaps", want_spot=False)
    gaps = complete(m)
    faults = {
        s: gaps[(gaps.asset == s) & (gaps.source == "print_risk_proxy")].ms.to_numpy()
        for s in MAJORS
    }
    results = []
    for n, (tag, d) in enumerate(checks(m)):
        kind, offset, threshold, look, scope = tag
        for period in PERIODS:
            sample = d[within(d, period)]
            for h in range(1, 9) if kind == "grid" else [4, 7, 8]:
                plans = orders(sample, "raw_" + str(h))
                t, _ = run(m, plans, risk=True)
                missing = (
                    sum(
                        int(((faults[s] >= r.entry_ms) & (faults[s] < r.exit_ms)).sum())
                        for s in MAJORS
                        if len(faults[s])
                        for r in t[(t.asset == s) & (t.status == "filled")].itertuples()
                    )
                    if len(t)
                    else 0
                )
                results.append(
                    dict(
                        kind=kind,
                        mark_proxy_minutes=missing,
                        offset=offset,
                        threshold_bp=threshold,
                        look=look,
                        scope=scope,
                        period=period,
                        hours=h,
                        **stats(t, period),
                    )
                )
        if n % 3 == 0:
            print(n, tag, len(d), flush=True)
    full = pd.DataFrame(results)
    base = full.query("kind=='grid' & offset=='0' & threshold_bp==60")
    ref = pd.read_csv(T / "raw_runs.csv")
    for r in base.itertuples():
        g = ref[
            (ref.data == "gaps")
            & (ref.rule == "raw_" + str(r.hours))
            & (ref.period == r.period)
        ]
        assert len(g) == 1 and abs(r.net - g.iloc[0].net) < 1e-6
    csv(results, "clock_threshold.csv.gz")


def models():
    m = Market("gaps")
    inputs = Inputs(m)
    outcomes = []
    scores = []
    ref = pd.read_csv(T / "performance.csv")
    for offset in (-15, 0, 15):
        c = shift(calendar(), offset)
        h = histories(m, c, inputs.cb)
        for threshold in (45, 60, 75):
            d = compute(m, c, threshold)
            labels = raw_labels(m, d)
            x = construct(m, inputs, h, d, labels)
            a = walk(x, labels, "M2", last="2026-11")[0]
            b = walk(x, labels, "F", last="2026-11")[0]
            panel = d.assign(
                accept=a > 0,
                F=b > 0,
                dual=labels.dual,
                available=np.isfinite(a),
                M2_bp=a,
                F_bp=b,
            )
            scores.append(
                panel[
                    [
                        "date",
                        "asset",
                        "side",
                        "t",
                        "M2_bp",
                        "accept",
                        "F_bp",
                        "F",
                        "dual",
                        "available",
                    ]
                ].assign(offset=offset, threshold_bp=threshold)
            )
            for period in ["test", "test_early", "late"]:
                sample = panel[within(panel, period)]
                for rule in CORE:
                    t, _ = run(m, orders(sample, rule), risk=True)
                    v = stats(t, period)
                    outcomes.append(
                        dict(
                            offset=offset,
                            threshold_bp=threshold,
                            period=period,
                            rule=rule,
                            opportunities=len(sample),
                            before_fit=(~sample.available).sum(),
                            **v,
                        )
                    )
                    if offset == 0 and threshold == 60:
                        old = ref[
                            (ref.period == period)
                            & (ref.rule == rule)
                            & (ref.data == "gaps")
                            & (ref["case"] == "base")
                        ]
                        assert len(old) == 1 and abs(v["net"] - old.iloc[0].net) < 1e-6
            print("trained", offset, threshold, len(d), flush=True)
    csv(outcomes, "model_grid.csv")
    csv(pd.concat(scores, ignore_index=True), "model_grid_scores.csv.gz")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--scope", choices=["raw", "models", "both"], default="both")
    args = p.parse_args()
    if args.scope != "models":
        raw_grid()
    if args.scope != "raw":
        models()
