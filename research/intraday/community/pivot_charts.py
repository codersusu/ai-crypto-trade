"""Post-selection chart intervals specified by the original script's author.

The baseline account code and the primary signal pack remain untouched.
"""

from __future__ import annotations

import argparse
import ctypes as ct
from functools import lru_cache
import hashlib
import subprocess as sp
from unittest.mock import patch

import numpy as np
import pandas as pd

import execution
from channels import stoch, recent, pivot, K_PIVOT
from channel_replay import periods
from research import stat
from bars import collapse
from ledger import verify
from recipes import emit
from market import load, csv
from quotes import CACHE, ROOT, ANCHORS
from public_data import T


def decisions(b, tf):
    width = 1440 // tf
    assert tf in (5, 15, 30) and len(b) % width == 0
    day = np.arange(len(b)) // width
    grouped = b.groupby(day)
    high = grouped.high.max().shift()
    low = grouped.low.min().shift()
    close = grouped.close.last().shift()
    pp = (high + low + close).where(grouped.close.count().shift() == width) / 3
    typical = (b.open + b.high + b.low + b.close) / 4.0
    vwap = (typical * b.volume).groupby(day).cumsum(
        skipna=False
    ) / grouped.volume.cumsum(skipna=False)
    k, d = stoch(b.close)
    buy = (k > d) & (k.shift() < d.shift())
    sell = (k < d) & (k.shift() > d.shift())
    before = after = False
    for frac in [0.0, 0.382, 0.618, 1.0]:
        line = np.repeat((pp - frac * (high - low)).to_numpy(), width)
        before = before | ((b.low < line) & (line < b.close))
        after = after | ((b.high > line) & (line > b.close))
    inside = (b.low < vwap) & (vwap < b.high)
    up = b.close > b.open
    down = b.close < b.open

    def rule(cross, direction, level):
        return (
            recent(cross)
            & recent(inside & direction)
            & level.shift(fill_value=False)
            & direction
            & direction.shift(fill_value=False)
        )

    result = rule(buy, up, before), rule(sell, down, after)
    if tf == 15:
        for x, y in zip(result, pivot(b), strict=True):
            np.testing.assert_array_equal(x, y)
    return result


@lru_cache(maxsize=6)
def compile_chart(tf, capped):
    assert tf in (5, 15, 30)
    text = (ROOT / "account.cpp").read_text()
    condition = "o.kind == 5 && t % 900 == 0"
    cap = "o.kind != 7 && o.kind != 8 && entry + 14400 < due"
    assert text.count(condition) == text.count(cap) == 1
    text = text.replace(condition, f"o.kind == 5 && t % {tf * 60} == 0")
    if not capped:
        text = text.replace(cap, "o.kind != 5 && " + cap)
    if tf == 15 and capped:
        assert text == (ROOT / "account.cpp").read_text()
    key = hashlib.sha256(text.encode()).hexdigest()[:22]
    out = CACHE / ("pivot_" + key + ".so")
    CACHE.mkdir(parents=True, exist_ok=True)
    if not out.exists():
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
                str(out),
                "-",
            ],
            input=text.encode(),
            check=True,
        )
    func = ct.CDLL(str(out)).replay
    func.argtypes = [ct.c_void_p] * 10
    func.restype = ct.c_int
    return func


def play(tf, capped, book, seconds, y, case, a, b):
    # A serial context for just this invocation. Never change the primary library.
    with patch.object(execution, "compiler", return_value=compile_chart(tf, capped)):
        d, r, f = execution.replay(book, seconds, y, case, a, b, channels=True)
    audit = verify(d, r, f, case, y, seconds)
    if not capped:
        assert not r.reason.eq(1).any()
    assert (
        (r.loc[r.reason.eq(2), "close_request"] - case.delay) % (tf * 60) == 0
    ).all()
    return d, r, audit


def run(symbol, market=None):
    if market is None:
        market = load(symbol, collect_seconds=True, rebuild=False)
    assert symbol == market.symbol
    y = execution.grid(market)
    c = symbol[:3].lower()
    ref = pd.read_csv(T / f"{c}_extra_performance.csv.gz")
    cash = pd.read_csv(T / f"{c}_extra_accounting.csv.gz")
    keys = ["period", "scenario"]
    benchmark = ref[ref.rule.eq("PIVOT_VW")].set_index(keys, verify_integrity=True)
    hashes = cash[cash.rule.eq("PIVOT_VW")].set_index(keys, verify_integrity=True)
    rows, accounts, errors = [], [], []
    for tf in (15, 5, 30):
        bars = collapse(market.bars, tf)
        buy, sell = decisions(bars, tf)
        path = emit(bars, tf, buy, sell, close_l=sell, close_s=buy, kind=K_PIVOT)
        for capped in (True, False):
            for period, (a, b) in periods("PIVOT_VW", market.days).items():
                env = dict(symbol=symbol, tf=tf, capped=int(capped), period=period)
                for name in ("standard", "gross"):
                    tag = dict(**env, scenario=name)
                    d, r, audit = play(
                        tf, capped, path, market.seconds, y, execution.CASES[name], a, b
                    )
                    row = stat(d, r)
                    if tf == 15 and capped:
                        w = benchmark.loc[period, name]
                        assert (
                            audit["movement_hash"]
                            == hashes.loc[(period, name), "movement_hash"]
                        )
                        for k in (
                            "final",
                            "trades",
                            "turnover",
                            "price",
                            "fee",
                            "funding_n",
                            "stress",
                        ):
                            np.testing.assert_allclose(
                                row[k], w[k], rtol=1.0e-10, atol=1.0e-7
                            )
                    rows.append(dict(**tag, **row))
                    errors.append(dict(**tag, **audit))
                    if name == "standard":
                        accounts.append(
                            d[["nav", "stress", "entries", "open", "turnover"]]
                            .reset_index()
                            .assign(**env)
                        )
            print(symbol, "pivot tf", tf, capped, len(rows), flush=True)
    for k, data in (
        ("performance", pd.DataFrame(rows)),
        ("accounting", pd.DataFrame(errors)),
        ("daily", pd.concat(accounts, ignore_index=True)),
    ):
        csv(data, CACHE / f"chart_{c}_{k}.csv.gz")


def combine():
    for k in ("performance", "accounting", "daily"):
        out = pd.concat(
            [pd.read_csv(CACHE / f"chart_{s[:3].lower()}_{k}.csv.gz") for s in ANCHORS],
            ignore_index=True,
        )
        csv(out, T / f"chart_{k}.csv.gz")
        if k == "performance":
            assert len(out) == 120
            print(
                out.query("scenario=='standard' and period in ['whole','late']")[
                    [
                        "symbol",
                        "tf",
                        "capped",
                        "period",
                        "trades",
                        "final",
                        "stress",
                        "over4h",
                        "max_minutes",
                    ]
                ]
                .round(3)
                .to_string(index=False),
                flush=True,
            )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("items", nargs="+", choices=[*ANCHORS, "combine"])
    for item in cli.parse_args().items:
        if item == "combine":
            combine()
        else:
            run(item)
