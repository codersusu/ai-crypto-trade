"""Reprice the six R12 paper strategies offline, without editing the frozen runs.

Run from the checkout with the same inputs as reproduce12.sh:
    OPENBLAS_NUM_THREADS=1 python3 -B engine/twelve/liquidity_sensitivity.py

These are scenarios, not reconstructed order books. A basis point (bp) is
0.01%. The hourly allowance uses the smaller adjacent hourly volume. The daily
cap stays at 2 bp. All-in one-way friction replaces the old 12-24 bp formula
and includes fees and spread/slippage relative to hourly VWAP. Funding, delisting
penalties, collateral reserves, size increments and retry logic stay unchanged.
Each period restarts from 1,000 USDT and compounds on its own fills.
F_shortcap is a supplementary target-only proxy. It caps F short weights
at 7% each and 25% combined, without reallocation, dynamic order checks or
changes to CF. It does not impose a cap on residual or marked holdings.

ratio = sum(filled notional) / sum(requested notional), both at open prices.
Daily alerts require at least 50 USDT of requests. DD is a positive loss
fraction. Shock counters count days with a hypothetical margin shortfall,
not observed liquidations. Failed simulations have no reported returns.
"""

import ctypes as ct
import subprocess
import tempfile
from itertools import product
from pathlib import Path
from unittest.mock import patch

import margin12
import numpy as np
import pandas as pd
import run12

NAMES = ("C_base", "E_base", "C_guard", "E_long150", "F_base", "CF_guard")
SHORT_PROXY = "F_shortcap"
PERIODS = ("whole", "late")
HOURLY_BP = (1, 5, 10)
FRICTION_BP = (None, 8, 10, 12)  # None selects R12's variable cost.
OUTPUT = margin12.DEST / "liquidity_sensitivity.csv"
CHECK = (
    "final",
    "cagr",
    "dd",
    "hourdd",
    "requested",
    "done",
    "ratio",
    "cost",
    "fund",
    "trades",
    "forced",
    "hour_limit",
    "breach10",
    "shock",
    "pair",
    "all_short",
    "outsize",
)


def scenario_kernel():
    """Compile one private R12 variant. Extend only the two execution parameters."""
    src = margin12.source()
    sites = {
        "double* audit) {": "double* audit, double hourlyBp, double fixedBp) {",
        "consume=.0001*params[2]": "consume=hourlyBp/10000.",
        "double feeRate=.0012*mult": "double feeRate=fixedBp>0 ? fixedBp/10000. : .0012*mult",
    }
    for key, replacement in sites.items():
        assert src.count(key) == 1, key
        src = src.replace(key, replacement)
    with tempfile.TemporaryDirectory() as work:
        lib = Path(work) / "scenario.so"
        subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-O3",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-shared",
                "-fPIC",
                "-x",
                "c++",
                "-",
                "-o",
                str(lib),
            ],
            input=src.encode(),
            check=True,
        )
        fn = ct.CDLL(str(lib)).run12
    fn.argtypes = [*margin12.kernel().argtypes, ct.c_double, ct.c_double]
    fn.restype = ct.c_int
    return fn


def short_cap(plan):
    ids, w = plan
    short = np.clip(-w, 0.0, 0.07)
    short *= 0.25 / np.maximum(0.25, short.sum(axis=1, keepdims=True))
    limited = np.maximum(0.0, w) - short
    assert np.all(limited >= w) and np.all(limited[w >= 0] == w[w >= 0])
    assert short.max() <= 0.07 and short.sum(axis=1).max() <= 0.25 + 1e-12
    assert np.any(limited != w)
    return ids, np.ascontiguousarray(limited, dtype="d")


def summarize(r):
    q = run12.stats(r)
    # Keep the stop timestamp even if a future scenario cannot finish.
    completed = len(r.y) - int(bool(r.stop))
    out = {
        "completed_days": completed,
        "failed": bool(r.stop),
        "stop_utc": q.get("stop_utc", ""),
        "breach10_hours": int(q["breach10"]),
        "single500_days": int(q["shock"]),
        "pair500_days": int(q["pair"]),
        "broad200_days": int(q["all_short"]),
        "single1131_days": int(q["outsize"]),
        "min_pair_room": q["pair_room"],
    }
    if r.stop:
        return out
    want, done = r.series("want"), r.series("done")
    assert np.all((0 <= done) & (done <= want + 1e-6))
    days = want >= 50
    execution = done[days] / want[days]
    turn = r.total("turn")
    out.update(
        final=q["final"],
        cagr=q["cagr"],
        dd=q["dd"],
        hourdd=q["hourdd"],
        requested=q["requested"],
        done=q["done"],
        ratio=q["done"] / q["requested"],
        eligible_days=int(days.sum()),
        median_ratio=np.median(execution),
        low_fill_days=int((execution < 0.5).sum()),
        attempts=int(r.total("attempts")),
        hour_limit=int(r.total("partial")),
        trades=int(q["trades"]),
        forced=int(q["forced"]),
        turn_usdt=turn,
        cost=q["cost"],
        effective_bp=q["cost"] / turn * 10000,
        fund=q["fund"],
        terminal_cost=r.total("damage"),
    )
    return out


def check_baseline(out, r, ref, nav):
    """Verify every baseline against published account totals and every daily NAV."""
    key = out["name"], out["period"]
    row = ref.loc[key]
    for field in CHECK:
        mapped = {
            "shock": "single500_days",
            "pair": "pair500_days",
            "all_short": "broad200_days",
            "outsize": "single1131_days",
            "breach10": "breach10_hours",
        }.get(field, field)
        np.testing.assert_allclose(
            out[mapped], row[field], rtol=1e-12, atol=1e-10, err_msg=f"{key}: {field}"
        )
    path = nav.loc[key]
    np.testing.assert_array_equal(path.day, np.arange(r.start, r.end + 1))
    for field in ("nav", "income", "fees"):
        np.testing.assert_allclose(
            r.series(field), path[field], rtol=1e-12, atol=1e-10, err_msg=f"{key}: daily {field}"
        )


def main():
    if not __debug__:
        raise RuntimeError("Enable assertions for R12 input and ledger checks")
    run12.start()  # verifies the frozen signal plan and market input hashes
    kernel = scenario_kernel()
    limited = short_cap(run12.engine.plans["F_base"])
    ref = margin12.read(margin12.DEST / "accounts.csv.gz", low_memory=False)
    ref = ref[(ref.capital == 1000) & (ref.test == "base")].set_index(["name", "period"])
    nav = margin12.read(margin12.DEST / "nav.csv.gz").set_index(["name", "period"]).sort_index()
    rows = []
    for hourly, fee in product(HOURLY_BP, FRICTION_BP):

        def replay(*args, hourly=hourly, fee=fee):
            return kernel(*args, hourly, fee or 0)

        # Scope the alternate kernel to this independent, single-process block.
        with patch.object(margin12, "kernel", return_value=replay):
            for name, period in product((*NAMES, SHORT_PROXY), PERIODS):
                proxy = name == SHORT_PROXY
                result = run12.engine.run(
                    "F_base" if proxy else name,
                    period,
                    capital=1000.0,
                    override=limited if proxy else None,
                )
                start, end = margin12.STAGES[period]
                row = dict(
                    name=name,
                    period=period,
                    start=start,
                    end=end,
                    capital=1000,
                    hourly_bp=hourly,
                    cost_model="R12" if fee is None else "fixed",
                    fixed_bp=fee,
                    **summarize(result),
                )
                if not proxy and hourly == 1 and fee is None:
                    check_baseline(row, result, ref, nav)
                if fee and not result.stop:
                    np.testing.assert_allclose(row["effective_bp"], fee, atol=1e-9, rtol=0)
                rows.append(row)
    frame = pd.DataFrame(rows)
    assert len(frame) == (len(NAMES) + 1) * len(PERIODS) * len(HOURLY_BP) * len(FRICTION_BP)
    frame.to_csv(OUTPUT, index=False, float_format="%.12g")
    print(f"{len(frame)} paths, {frame.failed.sum()} stops, all 12 R12 baselines reconciled")


if __name__ == "__main__":
    main()
