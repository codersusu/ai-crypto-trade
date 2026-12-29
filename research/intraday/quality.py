"""Summarize source integrity, post-repair coverage and historical lot limitations."""

import argparse
from hashlib import sha256
from repair import from_prints
from panel import raw_bars, minute_to_five
import numpy as np
import pandas as pd
from archive import CACHE, SOURCE, TABLE
from panel import CAL, calendar, panel
from replay import resolve_rules

MONTHLY = ["m1", "m5", "mark", "premium", "fund"]


def patch_records():
    z, _ = calendar()
    ticks = panel("minute")
    rows = []
    for item in pd.read_csv(SOURCE / "patch_prints.csv").itertuples():
        path = CACHE / item.file
        assert sha256(path.read_bytes()).hexdigest() == item.sha256
        pair, date = path.stem.split("-trades-")
        stat = {}
        m = from_prints(path, date, stat)
        assert stat["conflict_ids"] == stat["identical"] == stat["backwards"] == 0
        original = raw_bars("m1", pair, date[:7])[0][int(date[-2:]) - 1]
        miss = np.isnan(original[:, 0])
        i = z.index[(z.date == pd.Timestamp(date)) & (z.pair == pair)]
        assert len(i) == 1
        micro = minute_to_five(m[None])[0][0]
        np.testing.assert_array_equal(micro[miss], ticks[i[0], miss])
        rows.append(dict(symbol=pair, day=date, missing=miss.sum(), **stat))
    df = pd.DataFrame(rows)
    df.to_csv(TABLE / "patch_confirmation.csv", index=False)
    print(df.sum(numeric_only=True))


def manifests():
    frames = []
    rows = []
    for k in MONTHLY + ["oi"]:
        a = pd.read_csv(CACHE / f"manifest_{k}.csv", dtype=str, keep_default_na=False)
        assert not a.duplicated(["period", "symbol"]).any()
        assert a.status.isin(["404", "ok"]).all(), a.status.value_counts()
        if k == "oi":
            checks = pd.read_csv(
                CACHE / "oi_checks.csv", dtype=str, keep_default_na=False
            )
            good = a.status == "ok"
            assert len(a) == len(checks)
            for col in ["period", "symbol", "sha256", "bytes"]:
                assert a[col].equals(checks[col]), (
                    "Re-run oi_integrity.py after OI download"
                )
            assert checks.status[~good].eq("absent").all()
            assert checks.status[good].eq("ok").all()
            a["verified"] = checks.verified
            warm = pd.read_csv(
                SOURCE / "oi_warmup.csv", dtype=str, keep_default_na=False
            )
            a = pd.concat(
                [a.assign(warmup=0), warm.assign(warmup=1)], ignore_index=True
            )
        else:
            a["warmup"] = 0
        assert (a.verified[a.status == "ok"] == "1").all()

        def info(m):
            return dict(
                requests=len(m),
                verified=m.verified.eq("1").sum(),
                absent=m.status.eq("404").sum(),
                bytes=m.bytes.astype("int64").sum(),
            )

        rows.append(dict(kind=k, **info(a)))
        assert not a.duplicated(["period", "symbol"]).any()
        frames.append(a)
    out = pd.concat(frames, ignore_index=True)
    out.to_csv(
        SOURCE / "archives.csv.gz",
        compression=dict(method="gzip", mtime=0),
        index=False,
    )
    out.loc[
        out.status != "ok", ["kind", "period", "symbol", "status", "warmup"]
    ].to_csv(TABLE / "absences.csv", index=False)
    sums = pd.DataFrame(rows)
    sums.to_csv(TABLE / "archives.csv", index=False)
    print(sums.to_string(index=False))


def coverage():
    patch_records()
    summaries = []
    for k in MONTHLY:
        a = pd.read_csv(CACHE / f"quality_{k}.csv")
        summaries.append(dict(kind=k, **a.sum(numeric_only=True).to_dict()))
    pd.DataFrame(summaries).to_csv(
        TABLE / "validation.csv", index=False, float_format="%.0f"
    )
    z, r = calendar()
    tape = panel("minute")
    mark = panel("mark")
    fund = panel("fund")
    prem = panel("premium")
    comp = panel("conflict")
    step = resolve_rules()
    static = resolve_rules(static=True)
    rows = []
    grids = []
    for y in CAL.year.unique():
        idx = r[CAL.year == y].ravel()
        total = len(idx)
        miss = idle = 0
        for j in np.array_split(idx, 48):
            vol = tape[j, :, 3]
            miss += np.isnan(vol).sum()
            idle += (vol == 0).sum()
        sym = z.symbol.values[idx]
        cf = comp[idx]
        mark_na = np.isnan(mark[idx, :, 0]).sum()
        prem_na = np.isnan(prem[idx]).sum()
        funding = np.isfinite(fund[idx, :, 0])
        rows.append(
            dict(
                year=y,
                contract_days=len(idx),
                identities=len(set(sym)),
                old_identity_days=sum(v.endswith("@") for v in sym),
                minute_slots=total * 1440,
                missing_minute=miss,
                zero_minute=idle,
                tradable_minute=total * 1440 - miss - idle,
                five_slots=total * 288,
                comparison_missing=(cf < 0).sum(),
                comparison_conflict=(cf == 1).sum(),
                missing_mark=mark_na,
                missing_premium=prem_na,
                no_settlement=(~funding.any(axis=1)).sum(),
                funding_records=funding.sum(),
            )
        )
        grid = step[idx, 0]
        snap = static[idx, 0]
        valid = (grid > 0) & (snap > 0)
        grids.append(
            dict(
                year=y,
                contract_days=len(idx),
                no_previous_grid=int((~(grid > 0)).sum()),
                no_frozen_grid=int((~(snap > 0)).sum()),
                both_valid=valid.sum(),
                same=(valid & (grid == snap)).sum(),
                previous_coarser=(valid & (grid > snap)).sum(),
                previous_finer=(valid & (grid < snap)).sum(),
                snapshot_min_below_25=(static[idx, 1] < 25).sum(),
                snapshot_min_above_25=(static[idx, 1] > 25).sum(),
            )
        )
    data = pd.DataFrame(rows)
    data.to_csv(TABLE / "coverage.csv", index=False)
    pd.DataFrame(grids).to_csv(TABLE / "specifications.csv", index=False)
    print(data.to_string(index=False))
    print(data.sum().to_dict())


def position_disputes(z, r, oi, violation):
    """Trace discarded OI moves. Adjacent bars cannot reinstate any signal.

    A row t uses snapshots at t-25 and t-10. Include an extra 5m bar at
    either end for a timestamp-sensitivity check only. Even the last one
    ends at t-5. A wider-horizon match does not establish a correct clock.
    """
    from panel import V

    t, rank = np.where(violation == 1)
    row = r[t // 96, rank]
    end = row * 288 + (t % 96) * 3 - 2
    offsets = np.arange(-4, 1)
    window = end[:, None] + offsets
    # Guard the two UTC dates around a midnight decision.
    assert (z.id.values[window // 288] == z.id.values[row, None]).all()
    assert (
        (z.day.values[window // 288] * 288 + window % 288)
        == t[:, None] * 3 - 2 + offsets
    ).all()
    flow = panel("flow").reshape(-1, 8)
    q = flow[window, V]
    start_oi = oi[end - 3]
    end_oi = oi[end]
    delta = np.abs(end_oi - start_oi)
    primary = q[:, 1:4].sum(1)
    assert np.all(delta > 1.01 * primary)
    earlier = q[:, :3].sum(1)
    later = q[:, 2:].sum(1)
    extended = q.sum(1)
    x = pd.DataFrame(
        dict(
            decision_utc=CAL[t // 96] + pd.to_timedelta(t % 96 * 15, unit="min"),
            asset=z.symbol.values[row],
            rank=rank + 1,
            start_oi=start_oi,
            end_oi=end_oi,
            absolute_change=delta,
            base_volume=primary,
            five_earlier=earlier,
            five_later=later,
            widened_25m=extended,
        )
    )
    x.to_csv(
        TABLE / "positioning_disputes.csv.gz",
        index=False,
        compression=dict(method="gzip", mtime=0),
    )
    return len(x)


def positioning():
    z, r = calendar()
    a = pd.read_csv(CACHE / "quality_oi.csv", parse_dates=["date"])
    eligible = a.loc[a.eligible].copy()
    assert len(eligible) == np.count_nonzero(CAL >= pd.Timestamp("2021-12-01")) * 36
    eligible["year"] = eligible.date.dt.year
    oi = panel("oi").ravel()
    view = {
        k: np.load(CACHE / f"x_{k}.npy", mmap_mode="r")
        for k in ["oi_chg", "oi_ret", "oi_v", "oi_violation"]
    }
    stats = []
    per = []
    for year, g in eligible.groupby("year"):
        days = np.flatnonzero((CAL.year == year) & (CAL >= pd.Timestamp("2021-12-01")))
        s = r[days].ravel()
        grids = s[:, None] * 288 + np.arange(96) * 3
        both = (oi[grids - 2] > 0) & (oi[grids - 5] > 0)

        def panel_rows(k):
            return (
                view[k]
                .reshape(len(CAL), 96, 36)[days]
                .transpose(0, 2, 1)
                .reshape(len(s), 96)
            )

        ok = np.isfinite(panel_rows("oi_chg"))
        usable = (
            ok & np.isfinite(panel_rows("oi_v")) & np.isfinite(panel_rows("oi_ret"))
        )
        bad = panel_rows("oi_violation") == 1
        assert (bad <= both).all() and not (bad & ok).any()
        q = pd.DataFrame(
            dict(
                asset=z.symbol.values[s],
                year=year,
                grids=96,
                both=both.sum(1),
                violation=bad.sum(1),
                eligible=usable.sum(1),
            )
        )
        per.append(q.groupby(["asset", "year"]).sum().reset_index())
        cols = [
            "missing",
            "records",
            "disordered",
            "badtime",
            "invalid",
            "duplicates",
            "conflicts",
            "usable",
        ]
        stats.append(
            dict(
                year=year,
                contracts=len(g),
                expected=len(g) * 288,
                **g[cols].sum().to_dict(),
                decision_slots=both.size,
                both_endpoints=both.sum(),
                volume_breach=bad.sum(),
                no_volume_check=both.sum() - ok.sum() - bad.sum(),
                complete=usable.sum(),
            )
        )
    info = pd.DataFrame(stats)
    count = position_disputes(z, r, oi, view["oi_violation"])
    assert count == info.volume_breach.sum()
    info.to_csv(TABLE / "positioning.csv", index=False)
    pd.concat(per, ignore_index=True).to_csv(
        TABLE / "positioning_assets.csv", index=False
    )
    anomalies = a[
        (a.duplicates > 0)
        | (a.conflicts > 0)
        | (a.badtime > 0)
        | (a.invalid > 0)
        | (a.usable < 288)
    ]
    anomalies.to_csv(
        TABLE / "positioning_flags.csv.gz",
        index=False,
        compression=dict(method="gzip", mtime=0),
    )
    print(info.to_string(index=False))
    print(info.sum().to_dict())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parts", nargs="+", choices=["coverage", "positioning", "manifests"])
    for part in p.parse_args().parts:
        {"coverage": coverage, "positioning": positioning, "manifests": manifests}[
            part
        ]()
