"""Reconcile actual UTC funding timestamps with public API history.

Only after a payment occurred can a rate become a FUND signal. Settlement
marks never enter trading features. Replacements only fill archive holes.
"""

from hashlib import sha256
import json
import numpy as np
import pandas as pd
from archive import CACHE, SOURCE, TABLE
from panel import DAY, EPOCH, MO, MH, ML, calendar, panel


def load_direct():
    a = pd.read_csv(SOURCE / "direct.csv")
    frames = []
    for row in a.itertuples():
        if row.bytes == 0:
            continue
        data = (CACHE / row.file).read_bytes()
        assert sha256(data).hexdigest() == row.sha256
        items = json.loads(data)
        frames.extend(
            (
                x["symbol"],
                x["fundingTime"],
                float(x["fundingRate"]),
                float(x["markPrice"]) if x.get("markPrice") else np.nan,
            )
            for x in items
        )
    f = pd.DataFrame(frames, columns=["pair", "ts", "rate", "price"]).drop_duplicates()
    f["day"] = (f.ts - EPOCH) // DAY
    f["hour"] = f.ts // 3600000 % 24
    f["ms"] = f.ts % 3600000
    assert (f.ms < 60000).all()
    assert not f.duplicated(["pair", "day", "hour"]).any()
    return f


def compare():
    z, r = calendar()
    api = load_direct()
    eligible = z.reset_index(names="row")
    matches = api.merge(
        eligible, on=["pair", "day"], how="inner", validate="many_to_one"
    )
    a = panel("fund", "r+")
    m = panel("mark")
    x = np.full(a.shape[:2], np.nan)
    rr, hr = matches.row.values, matches.hour.values
    x[rr, hr] = matches.price
    arate = np.full(a.shape[:2], np.nan)
    atime = arate.copy()
    atime[rr, hr] = matches.ms
    arate[rr, hr] = matches.rate
    base = a[:, :, 0]
    common = np.isfinite(base) & np.isfinite(arate)
    mismatched = common & ((np.abs(base - arate) > 1e-12) | (atime != a[:, :, 1]))
    if mismatched.any():
        i, h = np.where(mismatched)
        pd.DataFrame(
            dict(
                symbol=z.symbol.values[i],
                date=z.date.values[i],
                hour=h,
                archive_rate=base[i, h],
                archive_ms=a[i, h, 1],
                api_rate=arate[i, h],
                api_ms=atime[i, h],
            )
        ).to_csv(CACHE / "fund_conflicts.csv", index=False)
        raise ValueError(f"{len(i)} funding conflicts: inspect before continuing")
    add = np.isfinite(arate) & ~np.isfinite(base)
    original = np.isfinite(base)
    a[add, 0] = arate[add]
    a[add, 1] = atime[add]
    a.flush()
    np.save(CACHE / "direct.npy", x)
    used = z["rank"].values > 0
    archive_only = original & ~np.isfinite(arate)
    ok = np.isfinite(base)
    direct = x > 0
    reference = m[:, ::12, MO]
    bounds = m[:, ::12, [ML, MH]]
    diff = np.where(direct, (x / reference - 1) * 1e4, np.nan)
    out = direct & ((x < bounds[:, :, 0] * 0.999) | (x > bounds[:, :, 1] * 1.001))
    rows = []
    for year in range(2021, 2027):
        keep = used & (z.date.dt.year.values == year)
        rows.append(
            dict(
                year=year,
                days=int(keep.sum()),
                archive=int(original[keep].sum()),
                overlap=int(common[keep].sum()),
                from_api=int(add[keep].sum()),
                archive_only=int(archive_only[keep].sum()),
                settlements=int(ok[keep].sum()),
                direct=int(direct[keep].sum()),
                missing_proxy=int((ok & ~(reference > 0))[keep].sum()),
                no_fee_day=int((~ok[keep].any(1)).sum()),
                off_bounds=int(out[keep].sum()),
                positive_ms=int((a[keep, :, 1] > 0).sum()),
                max_abs_basis_bp=float(np.nanmax(np.abs(diff[keep])))
                if np.isfinite(diff[keep]).any()
                else np.nan,
            )
        )
    tab = pd.DataFrame(rows)
    tab.to_csv(TABLE / "settlements.csv", index=False, float_format="%.8g")
    i, h = np.where(out)
    pd.DataFrame(
        dict(
            symbol=z.symbol.values[i],
            date=z.date.values[i],
            hour=h,
            rate=base[i, h],
            official=x[i, h],
            proxy=reference[i, h],
            low=bounds[i, h, 0],
            high=bounds[i, h, 1],
        )
    ).to_csv(TABLE / "settlement_disputes.csv", index=False)
    print(tab.to_string(index=False))
    print(
        "uncovered days",
        z.loc[used & ~ok.any(1), ["symbol", "date"]].head(20).to_dict("records"),
    )
    # Check gaps within contract periods. Stop at discontinuities in the sampled universe.
    cols = np.flatnonzero(ok.ravel())
    ix = cols // 24
    t = z.day.values[ix] * 24 + cols % 24
    wide = (
        (np.diff(t) > 8)
        & (z.id.values[ix[1:]] == z.id.values[ix[:-1]])
        & (np.diff(t) // 24 <= np.diff(ix))
    )
    wh = np.flatnonzero(wide) + 1
    wh = wh[(z.day.values[ix[wh]] - z.day.values[ix[wh - 1]]) == (ix[wh] - ix[wh - 1])]
    pd.DataFrame(
        dict(
            asset=z.symbol.values[ix[wh]],
            start_day=z.date.values[ix[wh - 1]],
            start_hour=t[wh - 1] % 24,
            end_day=z.date.values[ix[wh]],
            end_hour=t[wh] % 24,
            gap=t[wh] - t[wh - 1],
        )
    ).to_csv(TABLE / "settlement_gaps.csv", index=False)
    print("gaps >8h", len(wh))


if __name__ == "__main__":
    compare()
