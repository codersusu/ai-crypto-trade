"""Marketable orders against time-stamped top of book. No trade print required.

Build an isolated variant of account.cpp. Only arrival price and executable
quantity change. Bar signals, trade-triggered stops, time exits, fees,
funding and bookkeeping use the same code. No network or order API.
"""

from __future__ import annotations

import ctypes as ct
from dataclasses import dataclass, replace
import functools
import hashlib
import subprocess as sp

import numpy as np
import pandas as pd
from execution import DAYS, TRADES, FILLS, DAY, Case
from ledger import verify
from quotes import ROOT, CACHE, epoch_ms, DELAYS


@dataclass(frozen=True)
class Touch:
    case: Case = Case(cost=0)
    divisor: int = 2
    age_ms: int = 5000
    avoid_tie: bool = False


CONFIG = {
    "touch": Touch(),
    "no_commission": Touch(Case(fee=0, cost=0)),
    "four": Touch(Case(fee=4, cost=0)),
    "one_more": Touch(Case(cost=1)),
    "seven_more": Touch(Case(cost=7)),
    "full": Touch(divisor=1),
    "fresh": Touch(age_ms=1000),
    "exclude_ties": Touch(avoid_tie=True),
    "wait10": Touch(Case(cost=0, delay=10)),
    "wait120": Touch(Case(cost=0, delay=120)),
}


def pack(a, d):
    """Integer prices (1e-4 quote), 0.001 lots, age in ms."""
    use = np.searchsorted(DELAYS, np.arange(60) * 1000)
    np.testing.assert_array_equal(DELAYS[use], np.arange(60) * 1000)
    z = a[:, use].reshape(DAY, 6)
    out = np.zeros((DAY, 5), "i4")
    out[:, 4] = -1
    age = epoch_ms(d) * 1000 + np.arange(DAY) * 1_000_000 - z[:, 0]
    assert (age >= 0).all()
    sel = (age <= 5_000_000) & (z[:, 0] > 0) & (z[:, 2] > 0) & (z[:, 4] > z[:, 2])
    if not sel.any():
        return out
    q = z[sel][:, [2, 4, 3, 5]] * [10000, 10000, 1000, 1000]
    assert np.isfinite(q).all() and (q >= 0).all() and q.max() < 2**31 - 1
    np.testing.assert_allclose(q[:, :2], np.rint(q[:, :2]), rtol=0, atol=1e-5)
    out[sel, :2] = np.rint(q[:, :2]).astype("i4")
    out[sel, 2:4] = np.floor(q[:, 2:] + 1e-8).astype("i4")
    out[sel, 4] = np.ceil(age[sel] / 1000).astype("i4")
    return out


BBO = """
  const Top *book;
  I divisor, max_age, skip_same;
  I consumed = 0, last_second = -1000000, last_px = 0;
  bool use(I t) const {
    const auto &b = book[t];
    return b.age >= skip_same && b.age <= max_age;
  }
  I price(I t, I sign) const {
    return sign > 0 ? book[t].ask : book[t].bid;
  }
  I remaining(I t, I sign) const {
    return t - last_second <= 5 && price(t, sign) == last_px ? consumed : 0;
  }
  I available(I t, I sign, bool closing) const {
    if (!use(t)) return 0;
    I qty = (sign > 0 ? book[t].aq : book[t].bq) / divisor;
    return max(0, qty - (closing ? remaining(t, sign) : 0));
  }
"""


def source_code():
    s = (ROOT / "account.cpp").read_text()
    i, j = s.index("  I capacity("), s.index("  bool fill(")
    assert i < j
    s = s[:i] + BBO + s[j:]
    changes = [
        (
            "struct Account {",
            "struct Top { I bid, ask, bq, aq, age; };\n"
            "static_assert(sizeof(Top)==sizeof(I)*5);\nstruct Account {",
        ),
        (
            "double raw = reference(b, orderlots);",
            """(void)b;
    double raw = price(t, orderlots) * .0001;
    if (why == ENTRY) {
      consumed = 0; last_second = -1000000;
    } else {
      consumed = remaining(t, orderlots) + std::abs(orderlots);
      last_second = t; last_px = price(t, orderlots);
    }""",
        ),
        ("Fill *fills, I *used)", "Fill *fills, I *used, const Top *book)"),
        (
            "fills};",
            "fills, 1000., 1000., book, I(args[12]), I(args[13]), I(args[14])};",
        ),
        ("if (!snap.o)", "if (!a.use(entry))"),
        (
            "a.capacity(snap, a.reference(snap, side))",
            "a.available(entry, side, false)",
        ),
        ("a.capacity(tick, a.reference(tick, -side))", "a.available(t, -side, true)"),
    ]
    for old, new in changes:
        if s.count(old) != (2 if "capacity(tick" in old else 1):
            raise RuntimeError(f"review simulator at {old}")
        s = s.replace(old, new)
    return s


@functools.lru_cache(maxsize=1)
def compiler():
    source = source_code().encode()
    lib = CACHE / f"touch_{hashlib.sha256(source).hexdigest()[:16]}.so"
    if not lib.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        sp.run(
            [
                "g++",
                "-std=c++17",
                "-DCHANNEL_REPLAY",
                "-O3",
                "-shared",
                "-fPIC",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-x",
                "c++",
                "-o",
                str(lib),
                "-",
            ],
            input=source,
            check=True,
        )
    f = ct.CDLL(str(lib)).replay
    f.argtypes = [ct.c_void_p] * 11
    f.restype = ct.c_int
    return f


class IndependentPrices:
    """Supply raw, side-specific prices to the ordinary cash ledger."""

    def __init__(self, q, f, policy):
        self.second = f.second.to_numpy("i8")
        self.raw = np.empty((len(f), 5), dtype="i4")
        b = q[self.second]
        sign = f.lots.to_numpy() > 0
        self.raw[:, 0] = np.where(sign, b[:, 1], b[:, 0])
        cap = np.where(sign, b[:, 3], b[:, 2]) // policy.divisor
        assert ((b[:, 4] >= int(policy.avoid_tie)) & (b[:, 4] <= policy.age_ms)).all()
        units = np.abs(f.lots.to_numpy())
        assert (units <= cap).all()
        # Check that consecutive reductions cannot re-use consumed depth.
        trade = f.trade.to_numpy()
        exit_idx = np.flatnonzero(f.why.ne(0).to_numpy())
        ix = exit_idx[1:][trade[exit_idx[1:]] == trade[exit_idx[:-1]]]
        for j in ix:
            spent, k = units[j], j
            while (
                k > 0
                and trade[k] == trade[k - 1]
                and sign[k] == sign[k - 1]
                and self.second[k] - self.second[k - 1] <= 5
                and self.raw[k, 0] == self.raw[k - 1, 0]
            ):
                k -= 1
                spent += units[k]
            assert spent <= cap[j]

    def __getitem__(self, items):
        np.testing.assert_array_equal(items, self.second)
        return self.raw


def touch(signal, seconds, y, quotes, policy):
    c = policy.case
    n, nt = len(y) // 1440, len(signal.tickets)
    assert n > 0 and y.shape == (n * 1440, 10)
    assert seconds.shape == quotes.shape == (n * DAY, 5)
    assert policy.divisor in (1, 2) and 0 <= policy.age_ms <= 5000
    assert not c.adverse and c.fee >= 0 and c.cost >= 0 and c.delay in (2, 10, 120)
    assert signal.tickets.shape == (nt, 7)
    assert np.isfinite(signal.tickets).all()
    assert np.isin(signal.tickets[:, 6], range(9)).all()
    assert (np.abs(signal.tickets[:, 1]) == 1).all()
    minute = signal.tickets[:, 0]
    assert ((minute >= 0) & (minute < len(y)) & (minute % 1 == 0)).all()
    assert (np.diff(minute) > 0).all()
    for a in (signal.long_close, signal.short_close):
        assert a.ndim == 1 and (np.diff(a) > 0).all()
    capacity = max(2000, 4 * nt)
    while True:
        days = np.zeros((n, len(DAYS)))
        days[:, [4, 6]] = np.inf
        trades = np.zeros((nt, len(TRADES)))
        fills = np.empty((capacity, len(FILLS)))
        used = np.zeros(2, dtype="i4")
        args = np.array(
            [
                0,
                n,
                c.delay,
                c.fee,
                c.cost,
                0,
                1,
                capacity,
                nt,
                len(signal.long_close),
                len(signal.short_close),
                0,
                policy.divisor,
                policy.age_ms,
                policy.avoid_tie,
            ],
            dtype="f8",
        )
        blocks = (
            args,
            seconds,
            y,
            signal.tickets,
            signal.long_close,
            signal.short_close,
            days,
            trades,
            fills,
            used,
            quotes,
        )
        for a, k in zip(blocks, "diddiidddii", strict=True):
            assert a.flags.c_contiguous and a.flags.aligned
            assert a.dtype == np.dtype("i4" if k == "i" else "f8")
        result = compiler()(*(a.ctypes.data for a in blocks))
        if result == -1 and capacity < 5000000:
            capacity *= 2
            continue
        if result:
            raise RuntimeError((result, policy))
        break
    d = pd.DataFrame(days, columns=DAYS, index=pd.RangeIndex(n, name="day"))
    r = pd.DataFrame(trades[: used[0]].copy(), columns=TRADES)
    f = pd.DataFrame(fills[: used[1]].copy(), columns=FILLS)
    assert np.isfinite(days).all() and d.nav.gt(0).all()
    assert d.open.iloc[-1] == 0 and d.entries.sum() == d.exits.sum() == len(r)
    assert len(f) == len(r) + r.parts.sum()
    if len(r):
        assert (r.exit > r.entry).all() and (r.exit < n * DAY).all()
        assert np.all(r.minute.to_numpy()[1:] * 60 > r.exit.to_numpy()[:-1])
    mapped = IndependentPrices(quotes, f, policy)
    check = verify(d, r, f, replace(c, cap=False), y, mapped)
    return d, r, f, check
