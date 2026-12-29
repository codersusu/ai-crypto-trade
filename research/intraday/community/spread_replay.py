"""Replay six fixed cross-coin accounts. All minute indices start 2021-01-01 UTC."""

from __future__ import annotations

import argparse
from datetime import timedelta
import gc
import numpy as np
import pandas as pd
from market import csv
from public_data import T, D0
from spread_signals import leg, generate, N, day, RULES
from spread_model import replay, CASES, audit
from uncertainty import inference, weights, logret

VAL = day("2024-01-01")
LATE = day("2025-01-01")
PERIODS = {
    "early": (0, VAL),
    "validation": (VAL, LATE),
    "late": (LATE, N),
    "whole": (0, N),
    "since_log2": (day("2025-06-01"), N),
}


def run_one(a, b, name, method, trial):
    sig = generate(a.reference, b.reference, method)
    report = []
    paths = []
    records = []
    details = []
    for p, (i, j) in ({"test": (0, 100)} if trial else PERIODS).items():
        names = dict(rule=name, period=p)
        for label, case in CASES.items():
            r, f, base = replay(a, b, sig, case, i, j)
            nav, active, log = audit(a, b, r, f, case, i, j)
            assert abs(nav[-1] - base["final"]) < 1e-6
            assert (
                abs(
                    nav[-1]
                    - 1000
                    - log["price"]
                    - log["funding"]
                    + log["fee"]
                    + log["execution"]
                )
                < 1e-6
            )
            assert np.isfinite(nav).all() and len(nav) == j - i
            z = np.r_[1000.0, nav]
            dd = np.max(1 - z / np.maximum.accumulate(z))
            net = r.after.to_numpy(float) - r.before.to_numpy(float)
            duration = r.exit.to_numpy(float) - r.entry.to_numpy(float)
            assert abs(net.sum() - nav[-1] + 1000) < 1e-6
            turnover = f.turnover.sum()
            assert dd <= base["stress"] + 1.0e-7
            report.append(
                dict(
                    **names,
                    scenario=label,
                    leg_a=a.coin,
                    leg_b=b.coin,
                    start=str(D0 + timedelta(days=i)),
                    stop=str(D0 + timedelta(days=j)),
                    days=j - i,
                    **base,
                    **log,
                    orders=len(f),
                    trades=len(r),
                    paired=int(r.paired.sum()),
                    unwind=int(r.failed.sum()),
                    single=int(r.single.sum()),
                    partial=int(r.partial.sum()),
                    unpaired_minutes=int(r.minutes_unpaired.sum()),
                    max_wait=r.wait.max(),
                    mean_minutes=duration.mean() if len(r) else np.nan,
                    median_minutes=np.median(duration) if len(r) else np.nan,
                    over4h=(duration > 240).sum(),
                    under15=(duration < 15).sum(),
                    gross_volume=turnover,
                    wins=(net > 0).sum(),
                    outside_top5=net.sum() - np.sort(net)[-5:].sum(),
                    total=nav[-1] / 1000 - 1,
                    drawdown=dd,
                    cagr=(nav[-1] / 1000) ** (365 / (j - i)) - 1
                    if j - i >= 365
                    else np.nan,
                    all_in_budget_bp=(log["price"] + log["funding"]) * 1e4 / turnover
                    if turnover > 0
                    else np.nan,
                )
            )
            if label == "standard":
                paths.append(
                    pd.DataFrame(
                        dict(**names, day=np.arange(i, j), nav=nav, open=active)
                    )
                )
                if p in ("late", "whole"):
                    records.append(r.reset_index(names="id").assign(**names))
                    details.append(f.assign(**names))
        print("checked", name, p, len(report), flush=True)
    return report, paths, records, details


def bands(data):
    x = data.loc[data.period == "late"].pivot(index="day", columns="rule", values="nav")
    n, k = x.shape
    assert (n, k) == (699, 6)
    return pd.concat(
        [
            inference(logret(x.to_numpy()), 365, block, weights(n, block)).assign(
                rule=x.columns
            )
            for block in (30, 90)
        ],
        ignore_index=True,
    )


def run(trial):
    results = []
    daily = []
    records = []
    details = []
    checks = []
    stats = []
    # Load each coin once while retaining at most two complete minute histories.
    for left, right in (("BTC", ("ETH", "LTC", "XRP")), ("XMR", ("NEO",))):
        a, x = leg(left)
        checks.append(a.group)
        stats.extend(x)
        for c in right:
            b, y = leg(c)
            checks.append(b.group)
            stats.extend(y)
            for name, (u, v, method) in RULES.items():
                if u != left or v != c:
                    continue
                r, d, f, t = run_one(a, b, name, method, trial)
                results.extend(r)
                daily.extend(d)
                records.extend(f)
                details.extend(t)
                if trial:
                    return
            del b
            gc.collect()
        del a
        gc.collect()
    frame = pd.DataFrame(results)
    assert len(frame) == len(RULES) * len(PERIODS) * len(CASES)
    assert not frame.duplicated(["rule", "period", "scenario"]).any()
    paths = pd.concat(daily, ignore_index=True)
    for k, data in (
        ("performance", frame),
        ("daily", paths),
        ("trades", pd.concat(records, ignore_index=True)),
        ("fills", pd.concat(details, ignore_index=True)),
        ("calendar", pd.DataFrame(stats)),
    ):
        csv(data, T / ("spread_" + k + ".csv.gz"))
    csv(pd.DataFrame(checks), T / "spread_quality.csv")
    csv(bands(paths), T / "spread_bands.csv")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--probe", action="store_true")
    run(cli.parse_args().probe)
