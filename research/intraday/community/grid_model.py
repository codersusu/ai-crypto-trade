"""Contingent order engine and an independent quantity-and-cash reconciliation."""

from __future__ import annotations
import ctypes as ct
from dataclasses import dataclass, replace
import functools
import hashlib
import subprocess as sp
import numpy as np
import pandas as pd

from quotes import ROOT, CACHE, sha
from execution import STEP, DAY

DAYS = (
    "nav gross fees impact funding turn volume_passive settlements price_error entries flat forced "
    "cross partial submin pending eligible reject stale too_small strict_miss capacity_skip ambiguous "
    "cancel_risk inventory exposure_seconds peak trough stress max_exposure margin_min carry "
    "passive_pnl force_pnl cross_pnl current_fills maker opened_long paired"
).split()
FILLS = "second order submit units raw px fee cash why capacity wanted ref reference_time basis entry".split()
assert (len(DAYS), len(FILLS)) == (39, 15)
RULES = ("GRID", "PMM")


@dataclass(frozen=True)
class QuoteCase:
    maker: float = 2.0
    taker: float = 5.0
    cost: float = 1.0
    lag: int = 2
    share: float = 0.01
    any_print: bool = False


def cases(v):
    baseline = {
        "USDT": QuoteCase(),
        "USDC": QuoteCase(0, 4, 1),
        "Bitfinex": QuoteCase(0, 0, 3),
    }[v]
    return dict(
        standard=baseline,
        half=replace(baseline, share=0.005),
        any_print=replace(baseline, any_print=True),
        wait10=replace(baseline, lag=10),
        stress=replace(baseline, cost=7),
        gross=QuoteCase(0, 0, 0),
    )


@functools.lru_cache(maxsize=1)
def compiler():
    source = ROOT / "grid_sim.cpp"
    CACHE.mkdir(exist_ok=True, parents=True)
    lib = CACHE / f"grid_{sha(source)[:14]}.so"
    if not lib.exists():
        sp.run(
            [
                "g++",
                "-std=c++17",
                "-O3",
                "-shared",
                "-fPIC",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-o",
                str(lib),
                str(source),
            ],
            check=True,
        )
    call = ct.CDLL(str(lib)).run_grid
    call.argtypes = [ct.c_void_p] * 6
    call.restype = ct.c_int
    return call


def simulate(sec, y, cfg, rule, left, right, tick):
    assert 0 <= left < right <= len(sec) // DAY
    assert sec.shape == (len(y) * 60, 5) and y.shape == (len(y), 10)
    assert tick in (0.01, 0.1, 0.0, 1.0) and rule in RULES
    assert cfg.lag in (2, 10) and 0 < cfg.share <= 0.01
    assert min(cfg.maker, cfg.taker, cfg.cost) >= 0
    cap = max(2000, (right - left) * (140 if rule == "PMM" else 40))
    while True:
        params = np.array(
            [
                left,
                right,
                cap,
                cfg.lag,
                cfg.maker,
                cfg.taker,
                cfg.cost,
                cfg.share,
                tick,
                int(rule == "PMM"),
                int(cfg.any_print),
            ],
            dtype="f8",
        )
        days = np.zeros((right - left, len(DAYS)), dtype="f8")
        fills = np.empty((cap, len(FILLS)), dtype="f8")
        n = np.zeros(1, dtype="i4")
        args = (params, sec, y, days, fills, n)
        for a, k in zip(args, "didddi", strict=True):
            assert a.flags.c_contiguous and a.flags.aligned
            assert a.dtype == np.dtype("i4" if k == "i" else "f8")
        rc = compiler()(*(a.ctypes.data for a in args))
        if rc not in (0, 1):
            raise ValueError(f"cash stop at {rule}, code {rc}")
        if n[0] <= cap:
            break
        cap = int(n[0])
    d = pd.DataFrame(days, columns=DAYS, index=pd.RangeIndex(left, right, name="day"))
    f = pd.DataFrame(fills[: n[0]].copy(), columns=FILLS)
    assert np.isfinite(days).all() and (d.nav > 0).all()
    assert int(d.inventory.iloc[-1] != 0) == rc
    return d, f


def diff(a, b):
    err = float(np.max(np.abs(np.asarray(a) - np.asarray(b)), initial=0.0))
    assert np.isfinite(err) and err < 2e-6, err
    return err


def reconcile(sec, y, d, f, cfg, rule):
    """Treat a derivative as a cash trade with the same marked inventory.
    Check sign, arrival, post-only proxy, cap, basis, fee, funding and daily NAV.
    """
    left, right = int(d.index[0]), int(d.index[-1] + 1)
    t = f.second.to_numpy("i8")
    q = f.units.to_numpy("i8")
    side = np.sign(q)
    first = f.why.eq(0).to_numpy()
    passive = f.why.le(1).to_numpy()
    sizes = q * STEP
    flow = np.r_[0, np.cumsum(q)]
    assert np.all(np.diff(t) > 0) and (side != 0).all()
    assert (t >= left * DAY).all() and (t < right * DAY).all()
    assert (f.submit == f.order + cfg.lag).all() and (f.second >= f.submit).all()
    np.testing.assert_array_equal(first, flow[:-1] == 0)
    assert np.all(np.abs(flow[1:][~first]) < np.abs(flow[:-1][~first]))
    assert np.all(flow[1:][~first] * flow[:-1][~first] >= 0)
    assert (f.entry <= f.second).all() and f.why.isin([0, 1, 2, 3]).all()
    positions = np.cumsum(first) - 1
    np.testing.assert_array_equal(t[first][positions], f.entry)
    z = sec[t]
    raw = f.raw.to_numpy()
    assert (z[:, 0] > 0).all()
    diff(raw[~passive], z[~passive, 0] / 1e4)
    buy = z[:, 2 if cfg.any_print else 1] / 1e4
    sell = z[:, 1 if cfg.any_print else 2] / 1e4
    assert np.where(
        side[passive] > 0,
        buy[passive] < raw[passive] - 1e-8,
        sell[passive] > raw[passive] + 1e-8,
    ).all()
    assert (f.ref[passive] > 0).all()
    assert (f.reference_time[passive] < f.order[passive]).all()
    assert (f.submit[passive] // 14400 == f.second[passive] // 14400).all()
    if rule == "PMM":
        assert (f.order[passive] % 15 == 0).all()
        assert (f.order[passive] // 15 == f.second[passive] // 15).all()
    submit = f.submit.to_numpy("i8")[passive]
    # Check the latest strictly earlier observed trade at each maker arrival.
    prior = submit - 1
    for _ in range(60):
        missing = sec[prior, 0] == 0
        if not missing.any():
            break
        assert np.all(prior[missing] > 0)
        prior[missing] -= 1
    assert np.all(submit - prior <= 60) and np.all(sec[prior, 0] > 0)
    last = sec[prior, 3] / 1e4
    assert np.all((last - raw[passive]) * side[passive] >= last * 2e-4 - 1e-8)
    allowed = np.floor(z[:, 4] * cfg.share / (STEP * raw))
    np.testing.assert_array_equal(np.abs(q), np.minimum(allowed, f.wanted))
    assert np.all(np.abs(sizes) * raw <= z[:, 4] * cfg.share + 1e-7)
    px = raw * (1 + np.where(passive, 0.0, cfg.cost / 1e4) * side)
    fee = np.abs(sizes) * px * np.where(passive, cfg.maker, cfg.taker) / 1e4
    basis = px[first][positions]
    ref_error = max(diff(px, f.px), diff(basis, f.basis), diff(fee, f.fee))
    account = np.r_[1000.0, 1000.0 + np.cumsum(-sizes * px - fee)]
    events = y[left * 1440 : right * 1440]
    fund = events[events[:, 3] >= 0]
    at = fund[:, 3]
    live = flow[np.searchsorted(t, at)]
    income = -live * STEP * fund[:, 4] * fund[:, 5]
    inc = np.r_[0.0, income.cumsum()]
    at_fill = inc[np.searchsorted(at, t, side="right")]
    cash = account[1:] + flow[1:] * STEP * basis + at_fill
    cash_error = diff(cash, f.cash)
    capital = (account[:-1] + at_fill)[first]
    plan = y[f.order.to_numpy("i8")[first] // 60]
    allowed_size = f.wanted.to_numpy()[first] * raw[first] * STEP
    budget = np.minimum(capital * 0.25, plan[:, 1] * 0.001)
    assert np.all(allowed_size <= budget + 1e-7) and np.all(
        allowed_size + 1e-7 >= plan[:, 2]
    )
    assert np.all(allowed_size + raw[first] * STEP > budget - 1e-7)
    limits = np.arange(left + 1, right + 1) * DAY
    ix = np.searchsorted(t, limits)
    marks = y[limits // 60 - 1, 8]
    own = flow[ix]
    nav = account[ix] + own * STEP * marks + inc[np.searchsorted(at, limits)]
    nav_error = diff(nav, d.nav)
    np.testing.assert_array_equal(own, d.inventory)
    mark_error = diff(
        np.cumsum(d.gross - d.fees - d.impact + d.funding) + 1000 + d.carry, d.nav
    )
    funding_error = diff(np.diff(np.r_[0, inc[np.searchsorted(at, limits)]]), d.funding)
    assert np.count_nonzero(live) == d.settlements.sum()
    pnl = sizes * (basis - raw)

    def daily(a):
        return np.bincount(t // DAY - left, weights=a, minlength=right - left)

    gross_error = max(
        diff(daily(pnl), d.gross),
        diff(daily(fee), d.fees),
        diff(daily(sizes * (px - raw)), d.impact),
        diff(daily(np.abs(sizes) * px), d.turn),
        diff(daily(first), d.entries),
        diff(daily(flow[1:] == 0), d.flat),
        *(
            diff(daily(pnl * (f.why.to_numpy() == k)), d[col])
            for k, col in ((1, "passive_pnl"), (2, "force_pnl"), (3, "cross_pnl"))
        ),
    )
    return dict(
        fills=len(t),
        trades=int(first.sum()),
        settlements=int(np.count_nonzero(live)),
        cash_error=cash_error,
        nav_error=nav_error,
        mark_error=mark_error,
        gross_error=gross_error,
        price_error=ref_error,
        funding_error=funding_error,
        movement_hash=hashlib.sha256(np.c_[t, q].astype("<i8").tobytes()).hexdigest(),
    )
