"""Independent cash-and-units ledger. Does not reuse simulator accounting."""

from __future__ import annotations

import hashlib
import numpy as np
from execution import STEP, DAY


def largest_delta(a, b):
    e = np.max(np.abs(np.asarray(a) - np.asarray(b)), initial=0.0)
    assert e < 1e-6, e
    return float(e)


def verify(days, r, f, case, y, seconds):
    start = days.index[0]
    stop = days.index[-1] + 1
    ts = f.second.to_numpy(np.int64)
    signed = f.lots.to_numpy(np.int64)
    q = signed * STEP
    side = np.sign(signed)
    assert np.all(np.diff(ts) > 0)
    assert np.all(ts >= f.request)
    assert np.all(ts >= start * DAY) and np.all(ts < stop * DAY)
    raw = seconds[ts]
    assert (raw[:, 0] > 0).all() and (signed != 0).all()
    px = (np.where(side > 0, raw[:, 1], raw[:, 2]) if case.adverse else raw[:, 0]) / 1e4
    if case.cap:
        assert np.all(abs(q) * px <= raw[:, 4] * 0.01 + 1e-6)
    exec_px = px * (1 + side * case.cost / 10000)
    fee = np.abs(q) * exec_px * case.fee / 10000
    ref_error = max(
        largest_delta(px, f.reference),
        largest_delta(exec_px, f.price),
        largest_delta(fee, f.fee),
    )
    lots = np.r_[0, np.cumsum(signed)]
    entry = f.why.eq(0).to_numpy()
    np.testing.assert_array_equal(entry, lots[:-1] == 0)
    assert lots[-1] == 0
    assert (np.abs(lots[1:][~entry]) < np.abs(lots[:-1][~entry])).all()
    assert (np.sign(lots[:-1][~entry]) == -side[~entry]).all()
    count = np.cumsum(entry) - 1
    np.testing.assert_array_equal(count, f.trade)
    np.testing.assert_array_equal(ts[entry], r.entry)
    np.testing.assert_array_equal(ts[lots[1:] == 0], r.exit)
    np.testing.assert_array_equal(side[entry], r.side)
    # Convert the derivatives ledger to an equivalent synthetic cash and
    # inventory ledger. Whole trade notionals are debited/credited here.
    fiat = np.r_[1000.0, 1000.0 + np.cumsum(-q * exec_px - fee)]
    boundaries = np.arange(start + 1, stop + 1) * DAY
    k = np.searchsorted(ts, boundaries)
    fund = y[start * 1440 : stop * 1440]
    fund = fund[fund[:, 3] >= 0]
    at = fund[:, 3]
    present = np.searchsorted(ts, at)
    exposed = lots[present]
    income = -exposed * STEP * fund[:, 4] * fund[:, 5]
    running = np.r_[0.0, np.cumsum(income)]
    effective = np.searchsorted(at, ts, side="right")
    previous = np.searchsorted(at, boundaries)
    equity = fiat[k] + running[previous] + lots[k] * STEP * y[boundaries // 60 - 1, 8]
    inv_error = largest_delta(lots[k], days.open)
    nav_error = largest_delta(equity, days.nav)
    basis = exec_px[entry][count]
    free = fiat[1:] + running[effective] + lots[1:] * STEP * basis
    cash_error = largest_delta(free, f.cash)
    before = fiat[:-1][entry] + running[effective[entry]]
    sizing = y[r.minute.to_numpy(dtype=np.int64)]
    plan = np.minimum(before * 0.25, sizing[:, 1] * 0.001)
    assert ((r.want.to_numpy() * STEP * sizing[:, 0]) >= sizing[:, 2] - 1e-7).all()
    assert (abs(q[entry]) <= plan / sizing[:, 0] + 1e-8).all()
    assert (plan < (r.want.to_numpy() + 1) * STEP * sizing[:, 0] + 1e-7).all()
    assert ((plan + 1e-7) >= (r.want.to_numpy()) * STEP * sizing[:, 0]).all()
    assert np.all(r.lots <= r.want)
    assert np.all(r.entry - r.minute * 60 == case.delay)
    if len(r):

        def by_trade(flow):
            return np.bincount(count, weights=flow, minlength=len(r))

        trade_error = max(
            largest_delta(by_trade(-q * px), r.gross),
            largest_delta(by_trade(q * (exec_px - px)), r.cost),
            largest_delta(by_trade(fee), r.fee),
            largest_delta(r.after, free[lots[1:] == 0]),
            largest_delta(before, r.before),
        )
        assert np.min(r.low) > 0
    else:
        trade_error = 0.0
    funding_error = max(
        largest_delta(income.clip(min=0).sum(), days.received.sum()),
        largest_delta((-income).clip(min=0).sum(), days.paid.sum()),
    )
    assert np.count_nonzero(exposed) == days.settlements.sum()
    return dict(
        trades=len(r),
        fills=len(f),
        settlements=int((exposed != 0).sum()),
        collisions=int(np.isin(ts, at).sum()),
        price_error=ref_error,
        inventory_error=inv_error,
        nav_error=nav_error,
        cash_error=cash_error,
        trade_error=trade_error,
        funding_error=funding_error,
        movement_hash=hashlib.sha256(
            np.c_[ts, signed].astype("<i8").tobytes()
        ).hexdigest(),
    )
