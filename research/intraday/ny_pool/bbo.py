"""Replay the native bookTicker window, strictly from saved public extracts."""

from dataclasses import replace

import numpy as np
import pandas as pd

from account import CASES, IDX, Book
from base import CAL, HOURS, OUT, SRC, read, save
from increment import choices
from native import DELAYS, FIRST, LAST, MINUTES, universe
from same_side import LAGS, daily_path, inputs

NAMES = ("B36", "U36", "U36_range")
SPAN = (
    int(CAL.searchsorted(FIRST, side="right")),
    int(CAL.searchsorted(LAST, side="right")),
)
COSTS = ("base", "fees", "c16")


def load_quotes():
    x = universe()
    m = read("native_archives", SRC)
    assert np.array_equal(m.oid, x.oid)
    with (
        np.load(SRC / "native_quotes.npz") as a,
        np.load(SRC / "native_volume.npz") as v,
    ):
        for obj in [a, v]:
            assert np.array_equal(obj["oid"], x.oid)
            assert np.array_equal(obj["minutes"], MINUTES)
        assert np.array_equal(a["delays"], DELAYS)
        data, vol = a["quotes"], v["volume"]
    assert np.isfinite(data).all() and (data >= 0).all()
    assert np.array_equal(
        m.error.fillna("").ne(""), (data[:, :, :, 0] == 0).all((1, 2))
    )
    assert not (np.diff(data[:, :, :, 0].reshape(len(x), -1), axis=1) < 0).any()
    assert np.all(vol >= 0)
    return x, data, vol


def limits(v, u, lag, delayed):
    """Price, visible quantity and cause of a stale or adverse quote."""
    j = list(DELAYS).index(lag)
    rows = v[:, :, j]
    arrival = v[:, :, j + int(delayed)]
    buy = u > 0
    px = np.where(buy, rows[:, :, 3], rows[:, :, 1])
    end = np.where(buy, arrival[:, :, 3], arrival[:, :, 1])
    depth = np.minimum(
        np.where(buy, rows[:, :, 4], rows[:, :, 2]),
        np.where(buy, arrival[:, :, 4], arrival[:, :, 2]),
    )
    stale = (
        (rows[:, :, 0] <= 0)
        | (arrival[:, :, 0] <= 0)
        | (rows[:, :, 5] > 1000)
        | (arrival[:, :, 5] > 1000)
    )
    worse = ~stale & (u * (end - px) > 0)
    valid = ~(stale | worse)
    return np.where(valid, px, 0.0), np.where(valid, depth, 0.0), stale, worse


def setup(b, x, vol):
    """Use the same mark and settlement streams, with longer exit quote arrays."""
    ii = b.index[x.oid.to_numpy()]
    assert np.all(ii >= 0) and np.all(b.hours[ii + 1] - b.hours[ii] >= 9)
    sizes = np.repeat([2, 60, 60, 60], b.n)
    offsets = np.r_[0, np.cumsum(sizes)]
    q = np.zeros((offsets[-1], 3))
    pos = []
    for i, h in enumerate((0, *HOURS)):
        mask = np.flatnonzero(
            (MINUTES > h * 60) & (MINUTES <= (h * 60 + (59 if h else 1)))
        )
        ids = ii + i * b.n
        dest = offsets[ids, None] + 1 + np.arange(len(mask))
        compare = b.offsets[ids, None] + np.arange(len(mask))
        valid = compare < b.offsets[ids + 1, None]
        # Independently exported prior volume must equal the existing compact market.
        np.testing.assert_allclose(
            b.quotes[compare[valid], 2], vol[:, mask][valid], rtol=0, atol=1e-8
        )
        q[dest - 1, 2] = vol[:, mask]
        pos.append(dest)
    b.offsets = offsets
    b.quotes = q
    return np.hstack(pos)


def study():
    x, quotes, vol = load_quotes()
    b = Book()
    p = b.picks[["B36", "U36"]].copy()
    p["U36_range"] = choices(b, read("risk_day", SRC))["U36_range"]
    book = Book(override=(b.x, b.feat, p, SRC / "tape_market.npz"))
    active = Book(override=(b.x, b.feat, p, SRC / "direction_market.npz"))
    pos = setup(book, x, vol)
    sides = np.sign(x.ret.to_numpy())[:, None] * np.where(MINUTES == 1, 1, -1)
    raw = inputs("expanded")
    totals = []
    boundary = []
    details = []
    trials = []

    def record(model, rule, h, c, lag, ids, path, market, stale=None, worse=None):
        assert len(ids) == len(path) and np.isin(ids, x.oid).all()
        summary = market.summary(ids, path, SPAN)
        summary.pop("cagr")
        key = dict(model=model, rule=rule, hours=h, case=c, lag=lag)
        log = market.ledger(ids, path)
        index = np.searchsorted(x.oid.to_numpy(), ids)
        if stale is not None:
            summary["stale_in"] = int(stale[index, 0].sum())
            summary["adverse_in"] = int(worse[index, 0].sum())
            ix = int(np.flatnonzero(MINUTES == h * 60 + 1)[0])
            ok = path[:, IDX["status"]] == 0
            summary["stale_out"] = int(stale[index[ok], ix].sum())
            summary["adverse_out"] = int(worse[index[ok], ix].sum())
        summary["first_exit"] = int(summary["trades"] - summary["delays"])
        totals.append(dict(**key, **summary))
        if c == "base":
            details.append(
                log[
                    "oid date symbol before status qty order entry exit net funding after wait parts margin".split()
                ].assign(**key)
            )

    for rule in NAMES:
        ids = book.select(rule, SPAN)
        for h in HOURS:
            for c in COSTS:
                standard = CASES[c]
                wide = replace(standard, share=0.01)
                for mode, case in [("minute", standard), ("minute_1", wide)]:
                    record(mode, rule, h, c, 0, ids, b.path(ids, h, case), b)
                for lag in LAGS:
                    v, _ = daily_path(active, ids, h, wide, raw, lag)
                    record("direction", rule, h, c, lag, ids, v, active)
    for lag in LAGS:
        for delayed in (False, True):
            mode = "ioc250" if delayed else "top"
            price, depth, stale, worse = limits(quotes, sides, lag, delayed)
            book.quotes[pos, 0] = price
            book.quotes[pos, 1] = depth
            # Keep the first date's unresolved exposure visible. In particular,
            # never zero its P&L or infer a price from later quotes.
            assert stale[0, MINUTES > 480].all()
            oid = int(x.oid.iloc[0])
            assert oid == 22218
            for h in HOURS:
                case = replace(CASES["base"], share=0.01, price=4)
                info = dict(
                    oid=oid,
                    date=FIRST,
                    symbol=x.symbol.iloc[0],
                    model=mode,
                    lag=lag,
                    hours=h,
                )
                try:
                    v = book.path([oid], h, case)[0]
                    state = "rejected" if v[IDX["status"]] else "closed"
                except RuntimeError as err:
                    if h != 8 or err.args[0] != "unclosed" or err.args[1] != oid:
                        raise
                    v = np.asarray(err.args[-1])
                    assert v[IDX["qty"]] > 0 and v[IDX["parts"]] == 0
                    state = "open"
                boundary.append(
                    dict(
                        **info,
                        state=state,
                        qty=v[IDX["qty"]],
                        entry=v[IDX["entry"]],
                        exit=v[IDX["exit"]] if state == "closed" else np.nan,
                        net=v[IDX["net"]] if state == "closed" else np.nan,
                    )
                )
            for i, h in enumerate((0, *HOURS)):
                k = int(np.flatnonzero(MINUTES == h * 60 + 1)[0])
                s = quotes[:, k, list(DELAYS).index(lag)]
                good = (s[:, 0] > 0) & (s[:, 5] <= 1000)
                spread = np.divide(
                    (s[:, 3] - s[:, 1]) * 10000,
                    s[:, 3] + s[:, 1],
                    out=np.full(len(s), np.nan),
                    where=good,
                )
                for rule in NAMES:
                    use = x.oid.isin(book.select(rule, SPAN)).to_numpy()
                    trades = use & ~stale[:, k] & ~worse[:, k]
                    trials.append(
                        dict(
                            model=mode,
                            lag=lag,
                            hours=h,
                            rule=rule,
                            n=int(use.sum()),
                            stale=int((stale[:, k] & use).sum()),
                            worse=int((worse[:, k] & use).sum()),
                            usable=int(trades.sum()),
                            visible600=int(
                                ((price[:, k] * depth[:, k] >= 600) & trades).sum()
                            ),
                            median_half_bp=np.nanmedian(spread[use]),
                            p95_half_bp=np.nanquantile(spread[use], 0.95),
                        )
                    )
            for rule in NAMES:
                ids = book.select(rule, SPAN)
                for h in HOURS:
                    for c in COSTS:
                        case = replace(CASES[c], share=0.01, price=4)
                        v = book.path(ids, h, case)
                        record(mode, rule, h, c, lag, ids, v, book, stale, worse)
    save(pd.DataFrame(boundary), OUT / "bbo_boundary.csv")
    save(pd.DataFrame(totals), OUT / "bbo.csv")
    save(pd.concat(details, ignore_index=True), OUT / "bbo_ledger.csv.gz")
    save(pd.DataFrame(trials), OUT / "bbo_depth.csv")


if __name__ == "__main__":
    study()
