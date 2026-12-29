"""Reprice the original, frozen signals without retraining or changing selection."""

from __future__ import annotations

import itertools
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OLD = ROOT.parent
sys.path.insert(0, str(OLD))
from replay import Account, Scenario, signal  # noqa: E402
from signals import HORIZONS  # noqa: E402
from evaluate import periods, measure  # noqa: E402
from accounting import reconstruct  # noqa: E402

FLOORS = ("original", "calendar")
DELAYS = (1, 2, 7)
REF = {"first": {"first_print": True}, "vwap": {"vwap_only": True}, "adverse": {}}
BPS = (0.0, 4.5, 5.0, 6.0, 8.0, 12.0)
COLS = (
    "days cagr final drawdown stress_dd worst_day turnover entries entry_days last_entry price "
    "shortfall friction receipts payments penalty forced breakeven_bps net_per_side_bp "
    "min_margin two_min all_min one_min min_reject partial_entry partial_exit requested "
    "funding_events capacity_cut"
).split()


def new_floors(z):
    """Not a complete historical rulebook. Keep unknown instruments at 5 in this scenario."""
    return np.select(
        [
            z.symbol.eq("BTC") & z.date.ge("2026-04-15"),
            z.symbol.eq("BTC") & z.date.ge("2023-11-02"),
            z.symbol.eq("ETH") & z.date.ge("2023-11-02"),
            z.symbol.isin(["LINK", "ETC", "BCH", "LTC"]) & z.date.ge("2023-11-22"),
        ],
        [50.0, 100.0, 20.0, 20.0],
        5.0,
    )


def run():
    a = Account()
    baseline = pd.read_csv(OLD / "tables" / "price_checks.csv").set_index(
        ["rule", "period", "reference", "bps"]
    )
    prior = a.rules.copy()
    small = new_floors(a.z)
    out = []
    audit = []
    started = time.monotonic()
    for name, h in HORIZONS.items():
        sig = signal(name)
        for floor, (p, (start, stop)), delay, ref, bps in itertools.product(
            FLOORS, periods(name).items(), DELAYS, REF, BPS
        ):
            a.rules[:, 1] = prior[:, 1] if floor == "original" else small
            case = Scenario(bps=bps, delay=delay, **REF[ref])
            trace = ref == "vwap" and delay == 1 and bps == 6
            days, log = a.run(sig, h, start, stop, case, log=trace)
            r = measure(days)
            tag = dict(
                rule=name, period=p, floor=floor, delay=delay, reference=ref, bps=bps
            )
            if trace:
                _, res = reconstruct(a, sig, h, start, stop, case, days, log)
                assert res["nav_diff"] < 2e-7 and res["stress_diff"] < 2e-7
                audit.append({**tag, **res})
            if floor == "original" and delay == 2 and bps in [0, 5, 12]:
                frozen = baseline.loc[(name, p, ref, bps)]
                for k in (
                    "final",
                    "entries",
                    "drawdown",
                    "turnover",
                    "price",
                    "friction",
                    "shortfall",
                    "receipts",
                    "payments",
                    "one_min",
                ):
                    assert np.isclose(r[k], frozen[k], rtol=1.0e-9, atol=2.0e-7), (
                        tag,
                        k,
                        r[k],
                        frozen[k],
                    )
            out.append(
                {
                    **tag,
                    **{k: r[k] for k in COLS},
                    "below_500_flat": int(
                        ((days.nav < 500) & (days.open_end == 0)).sum()
                    ),
                }
            )
        print(
            "verified", name, len(out), round(time.monotonic() - started, 1), flush=True
        )
    f = pd.DataFrame(out)
    assert len(f) == 4536 and len(audit) == 84
    f.to_csv(
        ROOT / "tables" / "legacy.csv.gz",
        index=False,
        float_format="%.11g",
        compression={"method": "gzip", "mtime": 0},
    )
    pd.DataFrame(audit).to_csv(
        ROOT / "tables" / "legacy_check.csv", index=False, float_format="%.11g"
    )
    metrics = []
    for key, g in f.groupby(["period", "floor", "delay", "reference", "bps"]):
        assert len(g) == 14
        winner = g.nlargest(1, "cagr").iloc[0]
        metrics.append(
            dict(
                zip(["period", "floor", "delay", "reference", "bps"], key),
                positive=(g.cagr > 0).sum(),
                hits=(g.cagr >= 0.5).sum(),
                median=g.cagr.median(),
                min=g.cagr.min(),
                max=g.cagr.max(),
                best=winner.rule,
                final_median=g.final.median(),
            )
        )
    pd.DataFrame(metrics).to_csv(
        ROOT / "tables" / "legacy_groups.csv", index=False, float_format="%.11g"
    )


if __name__ == "__main__":
    run()
