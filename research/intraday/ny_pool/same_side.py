"""Directional tape checks and cash replay. No quote is treated as guaranteed."""

import argparse
import math
from dataclasses import replace

import numpy as np
import pandas as pd

from account import CASES, IDX, Book
from agg import PP
from base import HOURS, OUT, PERIODS, SRC, START_CASH, read, save
from uncertainty import draw

LAGS = (500, 5000)


class Slice:
    def __init__(self, a, lag):
        stamps = a["offset"]
        assert np.all(np.diff(stamps) >= 0) and np.all(stamps < 60000)
        n = stamps.searchsorted(lag)
        self.time = stamps[n:]
        self.price = a["price"][n:]
        v = a["qty"][n:]
        assert np.all(v > 0) and np.all(self.price > 0)
        self.cq = np.cumsum(v)
        self.cusd = np.cumsum(v * self.price)

    def take(self, request_lots, step):
        if request_lots <= 0 or not len(self.cq):
            return 0, 0.0, np.nan
        count = min(
            request_lots, int(math.floor((self.cq[-1] * 0.01) / step + 1.0e-10))
        )
        if count <= 0:
            return 0, 0.0, np.nan
        # Interpolate just the executed part of the final aggregate print.
        need = count * step / 0.01
        last = min(len(self.cq) - 1, int(np.searchsorted(self.cq, need)))
        px = (self.cusd[last] - (self.cq[last] - need) * self.price[last]) / need
        assert np.isfinite(px) and px > 0
        return count, px, int(self.time[last])


def inputs(name):
    meta = read(name + "_archives", SRC)
    sample = read(name, SRC)
    assert set(meta.oid) == set(sample.oid)
    assert meta.error.fillna("").eq("").all() and meta.sha256.str.len().eq(64).all()
    with np.load(SRC / (name + "_slices.npz"), allow_pickle=False) as z:
        result = {}
        for oid in meta.oid:
            for h in (0, *HOURS):
                a = z[f"{oid}_h{h}"]
                assert a.dtype == PP
                for lag in LAGS:
                    result[oid, h, lag] = Slice(a, lag)
    return result


def monthly(b):
    tickets = read("sample", SRC)
    data = inputs("sample")
    logs = []
    for rule, group in tickets.groupby("rule"):
        ids = b.effective[rule]
        for h in HOURS:
            v = b.path(ids, h)
            for a in group.itertuples():
                oid = int(a.oid)
                j = np.searchsorted(ids, oid)
                assert ids[j] == oid
                i = b.index[oid]
                step = b.inputs[i, 2]
                lots = int(v[j, IDX["lots"]])
                order = int(v[j, IDX["order"]])
                sign = b.inputs[i, 0]
                for lag in LAGS:
                    row = dict(
                        rule=rule,
                        hours=h,
                        oid=oid,
                        date=a.date,
                        symbol=a.symbol,
                        lag=lag,
                        status=v[j, IDX["status"]],
                        qty=lots * step,
                        request=order * step,
                        forced=v[j, IDX["forced"]],
                    )
                    for u, k, ix, label in [
                        (sign, 0, 0, "in"),
                        (-sign, h, HOURS.index(h) + 1, "out"),
                    ]:
                        seg = data[oid, k, lag]
                        qty, px, ms = seg.take(lots, step)
                        ref = b.quotes[b.offsets[ix * b.n + i] + 1, 1]
                        row[label + "_capacity"] = (
                            seg.cq[-1] * 0.01 if len(seg.cq) else 0.0
                        )
                        row[label + "_lots"] = qty
                        row[label + "_price"] = px
                        row[label + "_full"] = int(qty == lots and lots > 0)
                        row[label + "_ms"] = ms
                        row[label + "_bp"] = (
                            1.0e4 * u * (px / ref - 1)
                            if ref > 0 and qty == lots and qty > 0
                            else np.nan
                        )
                    row["both"] = row["in_full"] * row["out_full"]
                    row["pair_bp"] = row["in_bp"] + row["out_bp"]
                    logs.append(row)
    z = pd.DataFrame(logs)
    save(z, OUT / "monthly_tape.csv.gz")
    summary = []
    for (rule, h, lag), x in z.groupby(["rule", "hours", "lag"]):
        done = x[x.qty > 0]
        pair = done.pair_bp.dropna()
        summary.append(
            dict(
                rule=rule,
                hours=h,
                lag=lag,
                n=len(x),
                traded=len(done),
                matched=done.both.sum(),
                in_full=done.in_full.sum(),
                out_full=done.out_full.sum(),
                priced=len(pair),
                rate=done.both.mean(),
                median_pair_bp=pair.median(),
                mean_pair_bp=pair.mean(),
                p95_pair_bp=pair.quantile(0.95),
                p05_pair_bp=pair.quantile(0.05),
                median_in_ms=done.in_ms.median(),
                median_out_ms=done.out_ms.median(),
            )
        )
    save(pd.DataFrame(summary), OUT / "monthly_summary.csv")


def daily_path(b, ids, h, case, data, lag, *, core=None):
    # Both sizing and pre-order capacity use completed bars. No re-ranking.
    if len(ids) == 0:
        return np.empty((0, len(IDX))), np.empty((0, 4))
    history = []
    extra = []
    before = START_CASH
    hidx = HOURS.index(h) + 1
    original = b
    for oid in ids:
        # A combined rule uses the same cash account for the two disjoint
        # sets of days. Never resize each component from a separate balance.
        if core is not None:
            b = core if core.index[oid] >= 0 else original
        i = b.index[oid]
        step = b.inputs[i, 2]
        ref = b.inputs[i, 1]
        q = b.quotes
        wish = int(math.floor(case.budget * before / ref / step + 1.0e-10))
        order = min(
            wish, int(math.floor(case.share * q[b.offsets[i], 2] / step + 1.0e-10))
        )
        incoming = data[oid, 0, lag]
        lots, entry, in_ms = incoming.take(order, step)
        planned = b.offsets[hidx * b.n + i]
        prior = int(math.floor(case.share * q[planned, 2] / step + 1.0e-10))
        outlots, px, out_ms = data[oid, h, lag].take(min(lots, prior), step)
        path = b.path([oid], h, case, capital=before, tape=(lots, entry, outlots, px))[
            0
        ]
        if path[IDX["status"]] == 0:
            assert path[IDX["order"]] == order and path[IDX["lots"]] == lots
            extra.append([in_ms, out_ms, outlots, prior])
        else:
            extra.append([np.nan, np.nan, 0, prior])
        history.append(path)
        before = path[IDX["after"]]
        if before <= 0:
            break
    return np.asarray(history), np.asarray(extra)


def expanded(b, name_prefix="tape"):
    assert name_prefix in ("tape", "wide", "direction")
    is_signed = name_prefix == "direction"
    share = 0.001 if name_prefix == "tape" else 0.01
    selected = read("expanded", SRC)
    x = b.x.loc[selected.oid]
    assert len(x) == 2048
    for col in ["B36", "U36"]:
        assert np.array_equal(b.effective[col], selected.loc[selected[col], "oid"])
    risk = read("risk_day", SRC)
    p = b.picks[["B36", "U36"]].copy()
    p["U36_range"] = np.where(p.U36.isin(risk.oid[risk.ratio < 2]), p.U36, -1)
    market = Book(
        override=(
            b.x,
            b.feat,
            p,
            SRC / ("direction_market.npz" if is_signed else "tape_market.npz"),
        )
    )
    raw = inputs("expanded")
    accounts = []
    references = []
    ledgers = []
    for name in p.columns:
        for period in PERIODS:
            ids = market.select(name, period)
            for h in HOURS:
                matched = b.path(ids, h)
                if not is_signed:
                    rebuilt = market.path(ids, h)
                    np.testing.assert_allclose(matched, rebuilt, rtol=0, atol=1.0e-10)
                for case in ["base", "c16"]:
                    for lag in LAGS:
                        v, extra = daily_path(
                            market, ids, h, replace(CASES[case], share=share), raw, lag
                        )
                        who = ids[: len(v)]
                        info = market.summary(who, v, period)
                        tag = dict(
                            rule=name, period=period, hours=h, case=case, lag=lag
                        )
                        finished = (v[:, IDX["status"]] == 0) & (
                            v[:, IDX["forced"]] == 0
                        )
                        unfilled = (extra[:, 2] < v[:, IDX["lots"]]) & finished
                        assert np.array_equal(unfilled, v[:, IDX["wait"]] > 0)
                        info["full_first"] = int((finished & ~unfilled).sum())
                        info["first_exit_share"] = float(
                            (
                                extra[:, 2]
                                * market.inputs[market.index[who], 2]
                                * v[:, IDX["entry"]]
                            ).sum()
                            / v[:, IDX["notional"]].sum()
                        )
                        accounts.append(dict(**tag, **info))
                        if case == "base" and period == "all":
                            led = market.ledger(who, v).assign(
                                rule=name,
                                hours=h,
                                lag=lag,
                                in_ms=extra[:, 0],
                                out_ms=extra[:, 1],
                                first_exit_lots=extra[:, 2],
                            )
                            ledgers.append(led)
                            if info["bankrupt"] == 0:
                                sequence = market.daily(who, v, period)
                                alternative = b.daily(ids, matched, period)
                                boots = draw(
                                    np.stack(
                                        [sequence, sequence - alternative], axis=1
                                    ),
                                    90,
                                )
                                lo, hi = np.expm1(
                                    np.quantile(boots, [0.025, 0.975], axis=0) * 365
                                )
                                references.append(
                                    dict(
                                        **tag,
                                        lo=lo[0],
                                        hi=hi[0],
                                        relative_lo=lo[1],
                                        relative_hi=hi[1],
                                    )
                                )
        print("tape replay", name, len(accounts), flush=True)
    save(pd.DataFrame(accounts), OUT / (name_prefix + "_accounts.csv"))
    save(pd.DataFrame(references), OUT / (name_prefix + "_intervals.csv"))
    ledger = pd.concat(ledgers, ignore_index=True)
    cols = "rule hours lag date symbol oid status before step lots entry exit in_ms out_ms first_exit_lots parts wait net funding after margin".split()
    save(ledger[cols], OUT / (name_prefix + "_ledger.csv.gz"))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--all", action="store_true")
    p.add_argument("--mode", choices=["tape", "wide", "direction"])
    p.add_argument("--export", action="store_true")
    a = p.parse_args()
    b = Book()
    if a.export:
        from market import build

        build(b.x.loc[read("expanded", SRC).oid], "tape_market")
    monthly(b)
    if a.all:
        for name in ["tape", "wide", "direction"]:
            expanded(b, name)
    elif a.mode:
        expanded(b, a.mode)
