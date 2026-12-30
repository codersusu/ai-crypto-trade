"""Offline accounting interface. No fitted inputs, network or exchange credentials."""

import ctypes
import os
import re
import subprocess
from dataclasses import astuple, dataclass, replace
from functools import lru_cache

import numpy as np
import pandas as pd

from base import (
    CAL,
    HERE,
    HOURS,
    MAJORS,
    PERIODS,
    SRC,
    START_CASH,
    TEMP,
    N,
    digest,
    opens,
    read,
)
from choose import RULES, decide, measures

SOURCE = HERE / "engine.cpp"
FIELDS = [
    v.lower()
    for v in re.findall(
        r"\b[A-Z_]+\b", SOURCE.read_text().split("enum Field {", 1)[1].split("};", 1)[0]
    )[:-1]
]
IDX = {k: i for i, k in enumerate(FIELDS)}


@dataclass(frozen=True)
class Case:
    fee: float = 5.0
    friction: float = 3.0
    delay: int = 1
    share: float = 0.001
    price: int = 0
    funding: bool = True
    shrink: bool = False
    alt_min: float = 25.0
    severe: bool = False
    budget: float = 0.6
    fixed: bool = False


BASE = Case()
CASES = {
    "base": BASE,
    "zero": replace(BASE, fee=0.0, friction=0.0),
    "fees": replace(BASE, friction=0.0),
    "c12": replace(BASE, friction=7.0),
    "c16": replace(BASE, fee=10.0, friction=6.0),
    "lag6": replace(BASE, delay=6),
    "joint": replace(BASE, delay=6, fee=10.0, friction=6.0),
    "worse": replace(BASE, price=1),
    "nofund": replace(BASE, funding=False),
    "legacy": replace(BASE, price=2, share=0.01),
    "min100": replace(BASE, alt_min=100.0),
    "scaled": replace(BASE, shrink=True),
    "severe": replace(BASE, severe=True),
    "first": replace(BASE, price=3),
    "fixed": replace(BASE, fixed=True),
}


@lru_cache(maxsize=1)
def compiled():
    TEMP.mkdir(exist_ok=True, parents=True)
    lib = TEMP / ("account_" + digest(SOURCE)[:16] + ".so")
    if not lib.exists():
        t = lib.with_suffix("." + str(os.getpid()) + ".tmp")
        subprocess.run(
            [
                "g++",
                "-O3",
                "-std=c++17",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-fPIC",
                "-shared",
                str(SOURCE),
                "-o",
                str(t),
            ],
            check=True,
        )
        os.replace(t, lib)
    func = ctypes.CDLL(str(lib)).run_pool

    def ptr(typ):
        return np.ctypeslib.ndpointer(dtype=typ, flags=("C_CONTIGUOUS", "ALIGNED"))

    d = ptr(np.float64)
    integers = ptr(np.int64)
    func.argtypes = [
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int,
        ctypes.c_double,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        integers,
        d,
        d,
        integers,
        integers,
        d,
        d,
        d,
        ptr(np.int8),
        d,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    func.restype = ctypes.c_int
    return func


def floors(x):
    return np.select(
        [
            (x.symbol == "BTC") & (x.date >= "2026-04-15"),
            (x.symbol == "BTC") & (x.date >= "2023-11-02"),
            (x.symbol == "ETH") & (x.date >= "2023-11-02"),
        ],
        [50.0, 100.0, 20.0],
        5.0,
    )


class Book:
    def __init__(self, repair=False, override=None):
        if override is None:
            self.x = opens()
            self.feat = measures(self.x)
            self.picks = decide(self.x, self.feat)
            p = read("decisions")
            assert np.array_equal(self.picks, p[RULES])
            market = SRC / "market.npz"
        else:
            assert not repair
            self.x, self.feat, self.picks, market = override
        with np.load(market, allow_pickle=False) as m:
            self.oid = m["oid"]
            self.offsets = m["offsets"]
            self.hours = m["hour_ptr"]
            self.quotes = m["quotes"]
            self.marks = np.ascontiguousarray(m["marks"].cumsum(0) / 1e8)
            self.fund = m["fund"]
            self.conflicts = m["conflict"]
            end = m["terminal_px"]
        self.n = len(self.oid)
        self.index = np.full(len(self.x), -1, dtype="i8")
        self.index[self.oid] = np.arange(self.n)
        self.selected = self.x.loc[self.oid]
        a = self.selected
        self.days = self.x.day.to_numpy()
        self.symbols = self.x.symbol.to_numpy()
        self.effective = {
            rule: z[z >= 0]
            for rule in self.picks.columns
            for z in [self.picks[rule].to_numpy()]
        }
        self.single = {s: g.oid.to_numpy() for s, g in a.groupby("symbol")}
        if override is None:
            assert all(
                np.array_equal(self.effective[k], self.single[k]) for k in MAJORS
            )
        scale = self.feat.scale.to_numpy()
        den = scale[self.oid]
        eth = scale[(self.oid // N) * N + 1]
        resize = np.nan_to_num(np.minimum(eth / den, 1.0), nan=0.0)
        self.inputs = np.ascontiguousarray(
            np.column_stack(
                [
                    np.sign(a.ret),
                    a.close,
                    a.step,
                    floors(a),
                    a.terminal,
                    end,
                    resize,
                    ~a.symbol.isin(MAJORS),
                    a.allowed,
                ]
            ),
            dtype="f8",
        )
        assert len(self.offsets) == 4 * self.n + 1 and self.offsets[-1] == len(
            self.quotes
        )
        assert np.diff(self.offsets).min() >= 7 and self.quotes.shape[1] == 3
        count = self.hours[-1]
        assert len(self.hours) == self.n + 1 and np.diff(self.hours).min() >= 9
        assert self.marks.shape == (count * 12, 2) and self.fund.shape == (count, 6)
        assert self.conflicts.shape == (count * 12,)
        self.run = compiled()
        if repair:
            self.repair()

    def repair(self):
        z = read("zero_check")
        assert not z.loc[z.confirmed, "offset"].lt(0).any()
        for a in z[z.confirmed].itertuples():
            j = self.index[a.oid]
            assert j >= 0
            for b, dur in enumerate((0, 240, 420, 480)):
                start, stop = self.offsets[b * self.n + j : b * self.n + j + 2]
                ix = start + a.offset - dur
                if start <= ix < stop:
                    assert self.quotes[ix, 2] == 0
                    self.quotes[ix] = [a.trade_o, a.trade_q / a.trade_v, a.trade_v]

    def path(self, ids, h, case=BASE, capital=START_CASH, *, band=None, tape=None):
        ids = np.asarray(ids, dtype="i8")
        pick = np.ascontiguousarray(self.index[ids])
        assert (
            (ids >= 0).all()
            and (pick >= 0).all()
            and np.all(np.diff(self.days[ids]) > 0)
        )
        pars = np.array(astuple(case), dtype="f8")
        out = np.zeros((len(pick), len(FIELDS)), dtype="f8")
        if band is not None:
            assert (
                band.ndim == 2
                and band.shape[1] == 3
                and band.dtype == np.float64
                and band.flags.c_contiguous
                and band.flags.writeable
            )
        if tape is not None:
            tape = np.ascontiguousarray(tape, dtype="f8")
            assert tape.shape == (4,) and np.isfinite(tape).all() and case.delay == 1
        status = self.run(
            len(pick),
            self.n,
            HOURS.index(h) + 1,
            capital,
            len(FIELDS),
            self.inputs.shape[1],
            len(pars),
            pick,
            self.inputs,
            pars,
            self.offsets,
            self.hours,
            self.quotes,
            self.marks,
            self.fund,
            self.conflicts,
            out,
            0 if band is None else len(band),
            None if band is None else band.ctypes.data,
            None if tape is None else tape.ctypes.data,
        )
        if status > 0:
            raise RuntimeError(
                "unclosed", ids[status - 1], h, case, capital, out[status - 1].tolist()
            )
        if status < 0:
            raise ValueError("account invalid", status)
        return out

    def select(self, name, period="all"):
        lo, hi = PERIODS[period] if isinstance(period, str) else period
        z = (
            self.effective[name]
            if isinstance(name, str)
            else np.asarray(name, dtype="i8")
        )
        i, j = np.searchsorted(self.days[z], [lo, hi])
        return z[i:j]

    def ledger(self, ids, out):
        x = self.x.loc[
            ids, ["oid", "date", "symbol", "day", "t", "rank", "pool", "ret", "step"]
        ].reset_index(drop=True)
        return pd.concat([x, pd.DataFrame(out, columns=FIELDS)], axis=1)

    def daily(self, ids, out, period="all"):
        lo, hi = PERIODS[period] if isinstance(period, str) else period
        v = np.zeros(hi - lo)
        if len(out):
            assert out[:, IDX["bankrupt"]].sum() == 0
            v[self.days[ids] - lo] = np.log1p(
                out[:, IDX["net"]] / out[:, IDX["before"]]
            )
        return v

    def risk(self, ids, out):
        if not len(out):
            return np.array([]), np.array([])
        peaks = np.maximum.accumulate(
            np.r_[out[0, IDX["before"]], out[:, IDX["high"]]]
        )[:-1]
        dd = np.maximum(1 - out[:, IDX["low"]] / peaks, out[:, IDX["local_dd"]])
        flat = out[:, IDX["after"]]
        return dd, 1 - flat / np.maximum.accumulate(np.r_[out[0, IDX["before"]], flat])[
            1:
        ]

    def summary(self, ids, out, period="all", capital=START_CASH):
        lo, hi = PERIODS[period] if isinstance(period, str) else period
        dd, closed = self.risk(ids, out)
        done = out[:, IDX["status"]] == 0
        a = out[done]
        total = out.sum(0)
        final = out[-1, IDX["after"]] if len(out) else capital

        def get(k):
            return a[:, IDX[k]]

        pnl = get("net")
        n = len(a)
        dn = self.days[ids]
        syms = self.symbols[ids][done]
        assert abs(final - capital - total[IDX["net"]]) < 0.000001 * capital and np.all(
            (dn >= lo) & (dn < hi)
        )
        return dict(
            days=hi - lo,
            signals=len(out),
            trades=n,
            reject=len(out) - n,
            ending=final,
            net=final - capital,
            cagr=(final / capital) ** (365.0 / (hi - lo)) - 1,
            dd=dd.max(initial=0.0),
            close_dd=closed.max(initial=0.0),
            dd_day=str(CAL[dn[np.argmax(dd)]].date()) if n else "",
            win=np.mean(pnl > 0) if n else np.nan,
            avg_bp=get("net_bp").mean() if n else np.nan,
            median_bp=np.median(get("net_bp")) if n else np.nan,
            pf=pnl[pnl > 0].sum() / (-pnl[pnl < 0].sum())
            if (pnl < 0).any()
            else np.nan,
            best=pnl.max() if n else np.nan,
            worst=pnl.min() if n else np.nan,
            mean_size=get("exposure").mean() if n else np.nan,
            max_size=get("exposure").max(initial=0.0),
            margin=get("margin").min() if n else np.nan,
            max_wait=get("wait").max(initial=0.0),
            delays=sum(get("wait") > 0),
            partial=sum(get("lots") < get("ask")),
            longs=int((self.inputs[self.index[ids[done]], 0] > 0).sum()),
            eth=int((syms == "ETH").sum()),
            btc=int((syms == "BTC").sum()),
            assets=len(set(syms)),
            **{
                k: total[IDX[k]]
                for k in "gross friction commission turnover paid received funding events proxies bound penalty forced conflict flag bankrupt".split()
            },
        )


if __name__ == "__main__":
    b = Book()
    for c in ("legacy", "base"):
        for h in HOURS:
            ids = b.effective["B2"]
            a = b.path(ids, h, CASES[c])
            print(
                c,
                h,
                {
                    k: round(float(v), 5)
                    for k, v in b.summary(ids, a).items()
                    if k
                    in [
                        "net",
                        "trades",
                        "dd",
                        "funding",
                        "cagr",
                        "margin",
                        "gross",
                        "reject",
                    ]
                },
            )
