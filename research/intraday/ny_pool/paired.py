"""Fixed primary-coin and fallback combinations on comparable same-side fills."""

import copy
from dataclasses import replace

import numpy as np
import pandas as pd

from account import CASES, IDX, Book
from base import HOURS, OUT, PERIODS, SRC, read, save
from increment import choices
from same_side import Slice, daily_path, inputs

CORE = ("B2", "U_ADD", "U_ADD_range", "U_KEEP", "U_KEEP_range")
EXPANDED = ("B36", "U36", "U36_range")
MODES = ("tape", "wide", "direction")


def primary(b):
    ref = read("core_archives", SRC)
    ids = ref.oid.to_numpy()
    assert np.array_equal(b.effective["B2"], ids)
    raw = {}
    with np.load(SRC / "core_slices.npz") as f:
        for i in ids:
            for h in (0, *HOURS):
                raw[i, h, 500] = Slice(f[f"{i}_h{h}"], 500)
    with np.load(SRC / "core_exit.npz") as f:
        assert np.array_equal(f["oid"], ids)
        side = f["sides"]
    direct = copy.copy(b)
    index = b.index[ids]
    direct.index = np.full_like(b.index, -1)
    direct.index[ids] = index
    sizes = np.zeros(4 * b.n, dtype="i8")
    sizes[index] = 2
    for j in range(1, 4):
        sizes[index + j * b.n] = 60
    direct.offsets = np.r_[0, np.cumsum(sizes)]
    direct.quotes = np.zeros((direct.offsets[-1], 3))
    for j in range(4):
        ptr = index + j * b.n
        start = direct.offsets[ptr]
        direct.quotes[start] = b.quotes[b.offsets[ptr]]
        if j == 0:
            direct.quotes[start + 1] = b.quotes[b.offsets[ptr] + 1]
        else:
            direct.quotes[start[:, None] + np.arange(1, 60), 1:] = side[:, j - 1]
    normal = copy.copy(b)
    normal.index = direct.index
    return normal, direct, raw


def censored(b, ids, v, extra, h, flags, is_core):
    if not is_core:
        return 0, 0
    entry = exit_ = 0
    for oid, y, e in zip(ids, v, extra):
        if b.index[oid] < 0 or y[IDX["status"]] != 0:
            continue
        if flags[oid, 0] and y[IDX["order"]] > y[IDX["lots"]]:
            entry += 1
        if flags[oid, h] and min(y[IDX["lots"]], e[3]) > e[2]:
            exit_ += 1
    return entry, exit_


def run():
    b = Book()
    normal, direct, raw = primary(b)
    expanded = inputs("expanded")
    # Keep the original aggregate source for the three previously published
    # wider rules. For the primary leg in the four increments, use raw trades.
    merged = {**expanded, **raw}
    flags = read("core_windows", SRC).set_index(["oid", "hours"]).truncated.to_dict()
    picks = choices(b, read("risk_day", SRC))
    p = b.picks[["B2", "B36", "U36"]].copy()
    for k in (*CORE[1:], "U36_range"):
        p[k] = picks[k]
    assert not set(b.effective["B2"]) & set(p.U_ADD)
    paths = {}
    rows = []
    for mode in MODES:
        signed = mode == "direction"
        q = Book(
            override=(
                b.x,
                b.feat,
                p,
                SRC / ("direction_market.npz" if signed else "tape_market.npz"),
            )
        )
        main = direct if signed else normal
        share = 0.001 if mode == "tape" else 0.01
        old = (
            read(mode + "_accounts")
            .query("lag==500")
            .set_index(["rule", "hours", "period", "case"])
        )
        for rule in (*CORE, *EXPANDED):
            is_core = rule in CORE
            source = merged if is_core else expanded
            for period in PERIODS:
                ids = q.select(rule, period)
                for h in HOURS:
                    for case in ("base", "c16"):
                        conf = replace(CASES[case], share=share)
                        if not is_core:
                            # Cross-check every existing wide account from raw slices
                            # against the published cash endpoint, without routing.
                            v, more = daily_path(q, ids, h, conf, source, 500)
                            assert (
                                abs(
                                    v[-1, IDX["after"]]
                                    - old.loc[(rule, h, period, case), "ending"]
                                )
                                < 1e-6
                            )
                        else:
                            v, more = daily_path(
                                q, ids, h, conf, source, 500, core=main
                            )
                        assert len(ids) == len(v)
                        result = b.summary(ids, v, period)
                        outside = censored(main, ids, v, more, h, flags, is_core)
                        rows.append(
                            dict(
                                mode=mode,
                                rule=rule,
                                period=period,
                                hours=h,
                                case=case,
                                cap_in=outside[0],
                                cap_out=outside[1],
                                **result,
                            )
                        )
                        if case == "base":
                            paths[f"{period}_{mode}_{rule}_{h}"] = b.daily(
                                ids, v, period
                            )
            print("paired", mode, rule, len(rows), flush=True)
    save(pd.DataFrame(rows), OUT / "paired_capped.csv.gz")
    finish(b, p, normal, direct, merged, flags, pd.DataFrame(rows), paths)


def extend(merged, flags):
    # A longer time-ordered prefix can only change a fill that exhausted
    # the saved prefix. All earlier completed requests remain identical.
    longer = read("extended_windows", SRC)
    assert len(longer) == 464
    with (
        np.load(SRC / "core_slices.npz") as original,
        np.load(SRC / "extended_slices.npz") as extension,
    ):
        for record in longer.itertuples():
            oid = record.oid
            h = record.hours
            key = f"{oid}_h{h}"
            part = original[key]
            series = np.concatenate([part, extension[key]])
            assert len(part) == record.original and len(series) == record.retained
            merged[oid, h, 500] = Slice(series, 500)
            flags[oid, h] = record.truncated


def finish(b, p, normal, direct, merged, flags, totals, paths):
    extend(merged, flags)
    fix = totals.loc[(totals.cap_in + totals.cap_out) > 0]
    assert len(fix) == 8
    for mode, cases in fix.groupby("mode"):
        signed = mode == "direction"
        q = Book(
            override=(
                b.x,
                b.feat,
                p,
                SRC / ("direction_market.npz" if signed else "tape_market.npz"),
            )
        )
        main = direct if signed else normal
        for row in cases.itertuples():
            ids = q.select(row.rule, row.period)
            h = row.hours
            conf = replace(CASES[row.case], share=0.001 if mode == "tape" else 0.01)
            v, more = daily_path(q, ids, h, conf, merged, 500, core=main)
            assert len(v) == len(ids)
            count = censored(main, ids, v, more, h, flags, True)
            assert count == (0, 0), (row.rule, h, count)
            summary = b.summary(ids, v, row.period)
            for k, val in dict(cap_in=count[0], cap_out=count[1], **summary).items():
                totals.at[row.Index, k] = val
            if row.case == "base":
                paths[f"{row.period}_{mode}_{row.rule}_{h}"] = b.daily(
                    ids, v, row.period
                )
    assert totals[["cap_in", "cap_out"]].sum().sum() == 0
    save(totals, OUT / "paired_accounts.csv.gz")
    np.savez_compressed(OUT / "paired_daily.npz", **paths)


if __name__ == "__main__":
    run()
