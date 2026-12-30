"""Independent cash reconstruction for the fixed core and fallback combinations."""

import argparse
import numpy as np
import pandas as pd

from account import Book
from base import CAL, HERE, HOURS, OUT, SRC, START_CASH, digest, opens, read, save
from cash_check import trace
from increment import choices
from paired import CORE, primary
from ticket_check import printed, mark_streams, risk_summary


def export():
    # Raw mark data only. No account or predictor inputs from the prior study.
    z = read("core_archives", SRC)
    x = opens().loc[z.oid].reset_index(drop=True)
    records = []
    levels = np.empty((len(x), 540, 3), dtype="<i8")
    for sym, g in x.groupby("symbol"):
        p = HERE.parent / "ny_audit" / "cache" / f"mark1_{sym}.parquet"
        m = HERE.parent / "ny_audit" / "sources" / f"mark1_{sym}.csv.gz"
        a = pd.read_parquet(p, columns=["l", "h", "c"]).to_numpy()
        j = (g.day * 1440 + g.t).to_numpy()[:, None] + np.arange(540)
        r = a[j]
        assert np.isfinite(r).all() and (r > 0).all()
        tag = np.rint(r * 1e8).astype("<i8")
        assert np.max(np.abs(tag / 1e8 - r)) < 1e-9
        levels[g.index] = tag
        records.append(
            dict(
                symbol=sym,
                days=len(g),
                cache=p.name,
                sha256=digest(p),
                manifest=m.name,
                manifest_sha256=digest(m),
            )
        )
    save(pd.DataFrame(records), SRC / "core_marks.csv")
    v = levels.reshape(-1, 3)
    np.savez_compressed(
        SRC / "core_marks.npz",
        oid=x.oid.to_numpy(),
        changes=np.diff(v, axis=0, prepend=0),
    )


def raw_streams():
    with np.load(SRC / "expanded_slices.npz") as f:
        raw = {
            (i, h): f[f"{i}_h{h}"]
            for i in read("expanded", SRC).oid
            for h in (0, *HOURS)
        }
    with (
        np.load(SRC / "core_slices.npz") as f,
        np.load(SRC / "extended_slices.npz") as ext,
    ):
        for i in read("core_archives", SRC).oid:
            for h in (0, *HOURS):
                key = f"{i}_h{h}"
                v = f[key]
                if key in ext:
                    v = np.concatenate([v, ext[key]])
                raw[i, h] = v
    return raw


def check():
    b = Book()
    _, core, _ = primary(b)
    p = b.picks[["B2"]].copy()
    a = choices(b, read("risk_day", SRC))
    for k in CORE[1:]:
        p[k] = a[k]
    args = (b.x, b.feat, p)
    ref = Book(override=(*args, SRC / "tape_market.npz"))
    active = Book(override=(*args, SRC / "direction_market.npz"))
    marks = mark_streams(ref)
    with np.load(SRC / "core_marks.npz") as f:
        values = np.cumsum(f["changes"], axis=0).reshape(-1, 540, 3) / 1e8
        for oid, z in zip(f["oid"], values):
            marks[oid] = z
    take = printed(raw_streams(), 500)
    results = []
    ledgers = []
    with np.load(OUT / "paired_daily.npz") as reference:
        for rule in CORE:
            for h in HOURS:
                target = START_CASH * np.exp(
                    np.cumsum(reference[f"all_direction_{rule}_{h}"])
                )
                cash = START_CASH
                account = np.zeros(len(CAL))
                rows = []
                for oid in active.select(rule, "all"):
                    m = core if core.index[oid] >= 0 else active
                    obs, exits, _ = trace(
                        m, oid, h, cash, marks[oid], take=take, share=0.01
                    )
                    if obs is None:
                        continue
                    d = int(b.days[oid])
                    account[d] = obs["net"]
                    rows.append(
                        dict(
                            rule=rule,
                            hours=h,
                            date=str(CAL[d].date()),
                            symbol=b.symbols[oid],
                            before=cash,
                            ret=b.x.ret.at[oid],
                            parts=len(exits),
                            **obs,
                        )
                    )
                    cash = obs["after"]
                independent = START_CASH + account.cumsum()
                err = np.abs(independent - target)
                assert err.max() < 1e-6, (
                    rule,
                    h,
                    err.max(),
                    CAL[np.flatnonzero(err > 1e-6)[0]],
                )
                z = pd.DataFrame(rows)
                results.append(
                    dict(
                        rule=rule,
                        hours=h,
                        n=len(z),
                        ending=cash,
                        max_error=err.max(),
                        margin=z.margin.min(),
                        min_equity=z.equity_min.min(),
                        **risk_summary(z),
                    )
                )
                ledgers.append(
                    z[
                        "rule hours date symbol oid ret before qty entry exit parts end_min gross funding penalty net after margin".split()
                    ]
                )
            print("independent", rule, flush=True)
    save(pd.DataFrame(results), OUT / "paired_risk.csv")
    save(pd.concat(ledgers, ignore_index=True), OUT / "paired_detail.csv.gz")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--export", action="store_true")
    if p.parse_args().export:
        export()
    check()
