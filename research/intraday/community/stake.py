"""Change the intended entry fraction while retaining actual order constraints.

Both original modules are hash pinned. In a separate build, edit just one
coefficient in each of two independently implemented sizing formulas.
"""

from __future__ import annotations

import argparse
import ctypes as ct
from functools import lru_cache
import hashlib
from pathlib import Path
import runpy
import subprocess as sp
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd

from channels import DATES, all_extra
from recipes import SOURCE_DATES
from public_data import T
from quotes import CACHE, ROOT, ANCHORS
from market import csv, load
from research import L, N, stat
import execution
import ledger

SIZES = {25: ("standard",), 75: ("standard", "fee_only", "gross")}
PERIODS = {"whole": (0, N), "late": (L, N)}


def changed(file, expected, before, after):
    raw = (ROOT / file).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == expected
    assert raw.count(before) == 1
    return raw.replace(before, after)


@lru_cache(maxsize=1)
def separate():
    text = changed(
        "account.cpp",
        "c7446baa7fcc7aaeac60028397486bc997aadeabc999c0f99c1391d97eeb75bc",
        b"a.cash * .25",
        b"a.cash * .75",
    )
    audit = changed(
        "ledger.py",
        "7f6c9fa9f5d7f21825d051d0fe2acc08dcf7a9ed818986c065121475146aecbc",
        b"before * 0.25",
        b"before * 0.75",
    )
    CACHE.mkdir(exist_ok=True, parents=True)
    lib = CACHE / f"larger_{hashlib.sha256(text).hexdigest()[:16]}.so"
    if not lib.exists():
        sp.run(
            [
                "g++",
                "-x",
                "c++",
                "-std=c++17",
                "-DCHANNEL_REPLAY",
                "-O3",
                "-shared",
                "-fPIC",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-o",
                str(lib),
                "-",
            ],
            input=text,
            check=True,
        )
    engine = ct.CDLL(str(lib)).replay
    engine.argtypes = [ct.c_void_p] * 10
    engine.restype = ct.c_int
    with TemporaryDirectory(dir=CACHE) as td:
        p = Path(td) / "stake_audit.py"
        p.write_bytes(audit)
        check = runpy.run_path(str(p))["verify"]
    return engine, check


def play(pct, path, seconds, y, case, a, b):
    assert pct in SIZES
    if pct == 25:
        d, r, f = execution.replay(path, seconds, y, case, a, b, channels=True)
        check = ledger.verify
    else:
        func, check = separate()
        with patch.object(execution, "compiler", return_value=func):
            d, r, f = execution.replay(path, seconds, y, case, a, b, channels=True)
    audit = check(d, r, f, case, y, seconds)
    m = r.minute.to_numpy(dtype=np.int64)
    planned_notional = (r.want * execution.STEP) * y[m, 0]
    filled_notional = r.lots * execution.STEP * r.entry_px
    part = filled_notional / r.before
    target = r.before * pct / 100
    assert (planned_notional <= target + 1.0e-7).all()
    assert (planned_notional <= y[m, 1] * 0.001 + 1.0e-7).all()
    additional = dict(
        cap_previous=int((y[m, 1] * 0.001 < target).sum()),
        desired_before_liquidity=float(target.sum()),
        ordered=float(planned_notional.sum()),
        opened=float(filled_notional.sum()),
        peak_open_fraction=part.max(),
        typical_open_fraction=part.median(),
        above_equity=int((part > 1).sum()),
        buffer_cross_days=int((d.margin <= 0).sum()),
        last_entry=int(m[-1]) if len(m) else -1,
    )
    return d, r, audit, additional


def run(symbol, market=None):
    if market is None:
        market = load(symbol, collect_seconds=True, rebuild=False)
    assert symbol == market.symbol and market.days == N
    c = symbol[:3].lower()
    ref = pd.concat(
        [pd.read_csv(T / f"{c}{t}_accounting.csv.gz") for t in ("", "_extra")],
        ignore_index=True,
    )
    ref = ref.set_index(["rule", "period", "scenario"], verify_integrity=True)
    book = market.signals()
    book.update(all_extra(market.bars))
    y = execution.grid(market)
    cash, checks, daily = [], [], []
    for name in SOURCE_DATES | DATES:
        for period, (start, end) in PERIODS.items():
            for pct, scenarios in SIZES.items():
                env = dict(symbol=symbol, rule=name, period=period, budget=pct)
                for scenario in scenarios:
                    case = execution.CASES[scenario]
                    d, r, audit, extra = play(
                        pct, book[name], market.seconds, y, case, start, end
                    )
                    tag = dict(**env, scenario=scenario)
                    if pct == 25:
                        row = ref.loc[(name, period, scenario)]
                        assert audit["movement_hash"] == row.movement_hash
                    cash.append(dict(**tag, **stat(d, r), **extra))
                    checks.append(dict(**tag, **audit))
                    if scenario == "standard":
                        daily.append(
                            d[["nav", "stress", "entries", "open", "turnover"]]
                            .reset_index()
                            .assign(**env)
                        )
        print(symbol, "budget", name, len(cash), flush=True)
    for k, data in (
        ("performance", pd.DataFrame(cash)),
        ("accounting", pd.DataFrame(checks)),
        ("daily", pd.concat(daily, ignore_index=True)),
    ):
        csv(data, CACHE / f"stake_{c}_{k}.csv.gz")


def combine():
    for k in ("performance", "accounting", "daily"):
        z = pd.concat(
            [pd.read_csv(CACHE / f"stake_{s[:3].lower()}_{k}.csv.gz") for s in ANCHORS],
            ignore_index=True,
        )
        if k == "performance":
            assert len(z) == 464
            for key, g in z.groupby(["period", "budget", "scenario"]):
                assert len(g) == 58
                top = g.loc[g.final.idxmax()]
                print(
                    key,
                    int((g.final > 1000).sum()),
                    top.symbol,
                    top.rule,
                    round(top.final, 2),
                    round(top.cagr, 4),
                    round(top.stress, 4),
                    "max drawdown",
                    round(g.stress.max(), 4),
                    "buffer",
                    round(g.min_buffer.min(), 2),
                )
        csv(z, T / f"stake_{k}.csv.gz")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("items", nargs="+", choices=[*ANCHORS, "combine"])
    for item in cli.parse_args().items:
        if item == "combine":
            combine()
        else:
            run(item)
