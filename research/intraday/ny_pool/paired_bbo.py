"""Verify the fixed primary / fallback account against archived top of book."""

import argparse
import copy
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import replace

import numpy as np
import pandas as pd

from account import CASES, IDX, Book
from base import HOURS, OUT, SRC, opens, read, save
from bbo import COSTS, SPAN, limits, load_quotes, setup
from increment import choices
from native import CACHE, DELAYS, FIRST, LAST, MINUTES, download
from paired import censored, primary
from same_side import LAGS, daily_path, inputs

RULES = ("B2", "U_ADD_range", "U_KEEP_range")


def core_universe():
    ids = read("decisions").B2
    x = opens().loc[ids[ids >= 0]]
    x = x[(x.date > FIRST) & (x.date <= LAST)]
    assert len(x) == 60 and x.symbol.isin(["BTC", "ETH"]).all()
    return x.reset_index(drop=True)


def fetch():
    from extract import tape

    x = core_universe()
    CACHE.mkdir(parents=True, exist_ok=True)
    records = {}
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = [pool.submit(download, a) for a in x.itertuples()]
        for job in as_completed(futures):
            info, quotes = job.result()
            records[info["oid"]] = (info, quotes)
            if info["error"]:
                print("issue", info["oid"], info["error"][:140], flush=True)
            if len(records) % 5 == 0:
                print("received", len(records), flush=True)
    meta = pd.DataFrame([records[i][0] for i in x.oid])
    save(meta, SRC / "core_bbo_archives.csv.gz")
    assert meta.error.eq("").all()
    minute, _ = tape()
    m = x.t.to_numpy()[:, None] + MINUTES - 1
    v = minute[x.row.to_numpy()[:, None], m, 3]
    assert np.isfinite(v).all() and (v >= 0).all()
    np.savez_compressed(
        SRC / "core_bbo.npz",
        oid=x.oid.to_numpy(),
        minutes=MINUTES,
        delays=DELAYS,
        quotes=np.stack([records[i][1] for i in x.oid]),
        volume=v,
    )


def joined_quotes():
    x, book, prior = load_quotes()
    core = core_universe()
    m = read("core_bbo_archives", SRC)
    assert np.array_equal(m.oid, core.oid) and m.error.isna().all()
    assert m.sha256.str.len().eq(64).all() and (m.fresh > 0).all()
    with np.load(SRC / "core_bbo.npz", allow_pickle=False) as g:
        assert np.array_equal(core.oid, g["oid"])
        assert np.array_equal(g["minutes"], MINUTES)
        assert np.array_equal(g["delays"], DELAYS)
        v, q = g["volume"], g["quotes"]
        assert np.isfinite(q).all() and (q >= 0).all() and (v >= 0).all()
        assert (np.diff(q[:, :, :, 0].reshape(len(core), -1), axis=1) >= 0).all()
    cols = ["oid", "date", "symbol", "ret"]
    joined = pd.concat([x[cols], core[cols]], ignore_index=True)
    order = joined.oid.argsort().to_numpy()
    assert joined.oid.is_unique and len(joined) == 372
    return (
        joined.iloc[order],
        np.concatenate([book, q])[order],
        np.concatenate([prior, v])[order],
    )


def study():
    universe, data, vol = joined_quotes()
    b = Book()
    p = b.picks[["B2"]].copy()
    inc = choices(b, read("risk_day", SRC))
    for k in RULES[1:]:
        p[k] = inc[k]
    picked = {k: b.select(p[k][p[k] >= 0], SPAN) for k in RULES}
    assert sorted([*picked["B2"], *picked["U_ADD_range"]]) == list(
        picked["U_KEEP_range"]
    )
    idx = np.flatnonzero(universe.oid.isin(picked["U_KEEP_range"]))
    x = universe.iloc[idx].reset_index(drop=True)
    assert len(x) == 221 and x.date.is_unique and x.date.gt(FIRST).all()
    assert np.array_equal(x.oid, picked["U_KEEP_range"])
    # All fills of the two legs share the cash balance, even in quote models.
    book = copy.copy(b)
    pos = setup(book, x, vol[idx])
    s = np.sign(x.ret.to_numpy())[:, None] * np.where(MINUTES == 1, 1, -1)
    active = Book(override=(b.x, b.feat, p, SRC / "direction_market.npz"))
    _, core, raw = primary(b)
    merged = {**inputs("expanded"), **raw}
    flags = read("core_windows", SRC).set_index(["oid", "hours"]).truncated.to_dict()
    totals, ledger = [], []

    def record(model, rule, h, c, lag, path, stale=None, worse=None):
        ids = picked[rule]
        assert len(path) == len(ids)
        stats = b.summary(ids, path, SPAN)
        stats.pop("cagr")
        assert not stats["bankrupt"] and not stats["forced"]
        if stale is not None:
            rows = np.searchsorted(x.oid.to_numpy(), ids)
            k = int(np.flatnonzero(MINUTES == h * 60 + 1)[0])
            ok = path[:, IDX["status"]] == 0
            stats.update(
                stale_in=stale[rows, 0].sum(),
                adverse_in=worse[rows, 0].sum(),
                stale_out=stale[rows[ok], k].sum(),
                adverse_out=worse[rows[ok], k].sum(),
            )
        key = dict(model=model, rule=rule, hours=h, case=c, lag=lag)
        totals.append(dict(**key, **stats))
        if c == "base":
            columns = "oid date symbol before status qty order entry exit net funding after wait parts margin".split()
            ledger.append(b.ledger(ids, path)[columns].assign(**key))

    for name, ids in picked.items():
        for h in HOURS:
            for c in COSTS:
                config = CASES[c]
                wide = replace(config, share=0.01)
                for model, spec in [("minute", config), ("minute_1", wide)]:
                    record(model, name, h, c, 0, b.path(ids, h, spec))
                path, extra = daily_path(active, ids, h, wide, merged, 500, core=core)
                assert censored(core, ids, path, extra, h, flags, True) == (0, 0)
                record("direction", name, h, c, 500, path)
    for lag in LAGS:
        for delayed in (False, True):
            model = "ioc250" if delayed else "top"
            price, depth, stale, worse = limits(data[idx], s, lag, delayed)
            book.quotes[pos, 0] = price
            book.quotes[pos, 1] = depth
            for name, ids in picked.items():
                for h in HOURS:
                    for c in COSTS:
                        spec = replace(CASES[c], share=0.01, price=4)
                        path = book.path(ids, h, spec)
                        record(model, name, h, c, lag, path, stale, worse)
    all_rows = pd.DataFrame(totals)
    trades = pd.concat(ledger, ignore_index=True)
    assert len(all_rows) == 189 and len(trades) == (60 + 161 + 221) * 7 * 3
    assert (all_rows.signals == all_rows.trades + all_rows.reject).all()
    save(all_rows, OUT / "paired_bbo.csv")
    save(trades, OUT / "paired_bbo_ledger.csv.gz")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--fetch",
        action="store_true",
        help="Re-extract public inputs from the original archives and research cache",
    )
    fetch() if parser.parse_args().fetch else study()
