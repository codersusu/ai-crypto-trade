"""Replay the same rules against two initial corrections and one post-hoc check."""

from __future__ import annotations

import argparse
from datetime import date
import gc
import numpy as np
import pandas as pd

from repair_data import stem
from public_data import T, SRC, ANCHORS, D0
from quotes import CACHE, sha
from market import load, csv
from recipes import area, rotation, anchored, SOURCE_DATES
from channels import all_extra, DATES
from execution import DAY, CASES, grid, replay
from ledger import verify
from research import L, N, stat

CHANGES = ("VALUE", "VW_TREND", "VW_FADE")
PERIODS = {"late": (L, N), "whole": (0, N)}
RULES = list(SOURCE_DATES | DATES)
PHASES = ("original", "seconds", "both", "matched")


def renew(m, day, sec, z, hist):
    i = (day - D0).days
    assert 0 <= i < m.days
    assert sec.shape == (DAY, 5) and z.shape == (1440, 14) and hist.shape == (100,)
    before = m.seconds[DAY * i : DAY * (i + 1)]
    active = sec[:, 0] != 0
    live = z[:, 4] > 0
    raw = before[:, 0] != 0
    assert not (z[:, 13] > 0).any() and np.any(live)
    assert np.all(
        (sec[active, 1] >= sec[active, 0]) & (sec[active, 2] <= sec[active, 0])
    )
    assert np.array_equal(active.reshape(1440, -1).any(1), live)
    both = active & raw
    result = dict(
        new=int((active & ~raw).sum()),
        lost=int((~active & raw).sum()),
        original=int(raw.sum()),
        replacement=int(active.sum()),
        changed=int((both & (sec[:, 0] != before[:, 0])).sum()),
        amount_change=int(sec[:, 4].sum() - before[:, 4].sum()),
    )
    before[:] = sec
    m.moments[i * 1440 : (i + 1) * 1440] = z[:, [4, 5, 10]]
    m.profile[i] = area(hist, z[live, 2].min(), z[live, 1].max())
    return result


def acceptable_raw(row, source):
    """Allow skipped IDs only when every published valid minute reconciles."""
    return (
        source["status"] == "ok"
        and all(
            source[k] == 0
            for k in ("invalid", "pre", "post", "reverse", "duplicates", "reverse_id")
        )
        and row.trades_valid == 1440
        and row.trades_unmatched == row.trades_mismatch == 0
        and row.trades_active > 0
    )


def revise(m, *, raw=False):
    sym = m.symbol
    sources = pd.read_csv(SRC / "repair_archives.csv.gz").set_index(
        ["symbol", "day", "kind"]
    )
    calendar = pd.read_csv(T / "repair_days.csv")
    logs = []
    for r in calendar[calendar.symbol.eq(sym)].itertuples():
        kind = "trades" if raw else r.chosen
        if kind == "original":
            continue
        a = sources.loc[(sym, r.day, kind)]
        if raw and not acceptable_raw(r, a):
            continue
        p = stem(sym, r.day, kind).with_suffix(".npz")
        assert sha(p) == a.digest
        with np.load(p) as f:
            log = renew(
                m, date.fromisoformat(r.day), f["sec"], f["minute"], f["histogram"]
            )
        logs.append(
            dict(
                symbol=sym,
                day=r.day,
                source=kind,
                previous=r.chosen if raw else "original",
                **log,
            )
        )
    updated = {}
    tick = {"BTCUSDT": 0.30, "ETHUSDT": 0.03}[sym]
    rotation(updated, m.bars, m.profile, tick)
    anchored(updated, m.bars, m.moments)
    assert set(updated) == set(CHANGES)
    return updated, logs


def run(sym, *, market=None):
    m = load(sym, collect_seconds=True, rebuild=False) if market is None else market
    assert m.symbol == sym and m.days == N and m.seconds.shape == (N * DAY, 5)
    y = grid(m)
    book = m.signals()
    book.update(all_extra(m.bars))
    gc.collect()
    baseline = pd.concat(
        [
            pd.read_csv(T / (sym[:3].lower() + u + "_performance.csv.gz"))
            for u in ("", "_extra")
        ]
    )
    baseline = baseline[baseline.scenario.eq("standard")].set_index(["period", "rule"])
    assert m.days == N and len(RULES) == 29
    paths = []
    traces = []
    cached = {}
    case = CASES["standard"]
    print(sym, "replaying", flush=True)
    for phase in PHASES:
        if phase == "seconds":
            alternative, logs = revise(m)
        if phase == "both":
            book.update(alternative)
        if phase == "matched":
            update, raw_logs = revise(m, raw=True)
            assert len(raw_logs) == {"BTCUSDT": 21, "ETHUSDT": 19}[sym]
            book.update(update)
        for period, (start, stop) in PERIODS.items():
            for rule in RULES:
                tag = dict(symbol=sym, period=period, rule=rule, variant=phase)
                if phase == "both" and rule not in CHANGES:
                    # Identical input arrays and identical book. Reuse its exact fill check.
                    row, tr = cached[(period, rule)]
                    paths.append(dict(row, **tag))
                    traces.append(tr.assign(**tag))
                    continue
                d, r, f = replay(
                    book[rule], m.seconds, y, case, start, stop, channels=True
                )
                check = verify(d, r, f, case, y, m.seconds)
                metrics = stat(d, r)
                assert check.pop("trades") == metrics["trades"]
                ref = baseline.loc[(period, rule)]
                if phase == "original":
                    for k in (
                        "final",
                        "stress",
                        "fee",
                        "trades",
                        "turnover",
                        "price",
                        "over4h",
                        "exit_wait",
                    ):
                        np.testing.assert_allclose(
                            metrics[k], ref[k], rtol=1.0e-9, atol=1.0e-7
                        )
                over = (r.exit - r.entry) > 4 * 3600
                lag = f.second - f.request
                row = dict(
                    **tag,
                    **metrics,
                    nav_delta=metrics["final"] - ref.final,
                    stress_delta=metrics["stress"] - ref.stress,
                    trades_delta=metrics["trades"] - ref.trades,
                    max_wait=lag.max() if len(f) else 0,
                    over_4h_time=over.sum(),
                    long_delays=int((lag > 300).sum()),
                    net_too_long=float((r.after - r.before)[over].sum()),
                    **check,
                )
                tr = (
                    d[["nav", "stress", "entries", "open", "turnover"]]
                    .reset_index()
                    .assign(**tag)
                )
                if phase == "seconds":
                    cached[(period, rule)] = row, tr
                paths.append(row)
                traces.append(tr)
            print(sym, phase, period, len(paths), flush=True)
    assert len(paths) == len(PHASES) * len(PERIODS) * len(RULES)
    for name, r in [
        ("performance", pd.DataFrame(paths)),
        ("changes", pd.DataFrame(logs)),
        ("incremental", pd.DataFrame(raw_logs)),
        ("daily", pd.concat(traces)),
    ]:
        csv(r, CACHE / (sym + "_repair_" + name + ".csv.gz"))


def merge():
    for k in ("performance", "daily", "changes", "incremental"):
        t = pd.concat(
            [
                pd.read_csv(CACHE / (sym + "_repair_" + k + ".csv.gz"))
                for sym in ANCHORS
            ],
            ignore_index=True,
        )
        if k == "performance":
            assert (
                len(t) == 464
                and not t.duplicated(["symbol", "period", "rule", "variant"]).any()
            )
        csv(t, T / ("repair_" + k + ".csv.gz"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("steps", nargs="+", choices=[*ANCHORS, "combine"])
    for step in cli.parse_args().steps:
        if step == "combine":
            merge()
        else:
            run(step)
            gc.collect()
