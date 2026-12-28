"""Recover only published historical premium observations, leaving unavailable windows blank."""

from concurrent.futures import ThreadPoolExecutor
import json
import numpy as np
import pandas as pd
from panel import calendar, raw_bars, panel
from archive import CACHE, SOURCE, TABLE, retrieve
from supplement import query
from external import raw, manifest

COLUMNS = ["kind", "period", "symbol", "status", "bytes", "sha256", "verified"]


def api_close(pair, date):
    d = date.strftime("%Y-%m-%d")
    t0 = date.value // 10**6
    end = t0 + 86400000
    name = f"api/patch_premium/{pair}_{d}.json"
    m = raw((name, query("premiumIndexKlines", pair, t0, end, "5m")))
    result = np.full(288, np.nan)
    if m[2]:
        body = json.loads((CACHE / name).read_bytes())
        assert isinstance(body, list)
        for row in body:
            t, o, h, lo, c = map(float, row[:5])
            assert t0 <= t < end and (t - t0) % 300000 == 0 and row[6] == t + 299999
            i = int((t - t0) // 300000)
            assert not np.isfinite(result[i]) and h >= max(o, c) and lo <= min(o, c)
            result[i] = c
    return result, m


def recover():
    z, _ = calendar()
    p = panel("premium", "r+")
    cases = pd.read_csv(TABLE / "repair_premium.csv", parse_dates=["day"])
    rows = z.reset_index(names="row").merge(
        cases[cases.unresolved > 0],
        left_on=["date", "symbol"],
        right_on=["day", "asset"],
    )
    jobs = [
        ("premium1", (r.date.strftime("%Y-%m-%d"), r.pair), True)
        for r in rows.itertuples()
    ]
    print("Gaps", len(jobs), flush=True)
    with ThreadPoolExecutor(4) as pool:
        result = list(pool.map(retrieve, jobs))
    pd.DataFrame(result, columns=COLUMNS).to_csv(
        SOURCE / "patch_premium1.csv", index=False
    )
    assert all(r[3] in ("ok", "404") for r in result)
    audit = []
    logs = []
    for r, rec in zip(rows.itertuples(), result):
        day = rec[1]
        m, _ = raw_bars("premium1", r.pair, day)
        g = m.reshape(288, 5, 9)
        close = np.where(np.isfinite(g[:, :, 0]).all(1), g[:, 4, 3], np.nan)
        # Reconstruct the prior input on re-runs, even when the panel has
        # already been repaired. Preserve every valid original observation.
        ym = day[:7]
        base = raw_bars("premium", r.pair, ym)[0][r.date.day - 1, :, 3].copy()
        daily = raw_bars("premium", r.pair, day)[0][0, :, 3]
        base = np.where(np.isfinite(base), base, daily)
        assert np.isnan(base).sum() == r.unresolved
        both = np.isfinite(base) & np.isfinite(close)
        diff = (np.abs(base - close) > 1e-10) & both
        take = ~np.isfinite(base) & np.isfinite(close)
        base[take] = close[take]
        n_api = api_diff = api_overlap = 0
        if not np.isfinite(base).all():
            other, log = api_close(r.pair, r.date)
            logs.append(log)
            extra = (~np.isfinite(base)) & np.isfinite(other)
            api_overlap = int((np.isfinite(base) & np.isfinite(other)).sum())
            api_diff = int((np.abs(base - other) > 1e-10).sum())
            base[extra] = other[extra]
            n_api = int(extra.sum())
        p[r.row] = base
        audit.append(
            dict(
                day=day,
                symbol=r.symbol,
                eligible=r.eligible,
                before=r.unresolved,
                minute_overlap=both.sum(),
                minute_mismatch=diff.sum(),
                from_minutes=take.sum(),
                api_overlap=api_overlap,
                api_mismatch=api_diff,
                from_api=n_api,
                remaining=np.isnan(base).sum(),
            )
        )
    p.flush()
    manifest("premium_api", logs)
    a = pd.DataFrame(
        audit,
        columns=[
            "day",
            "symbol",
            "eligible",
            "before",
            "minute_overlap",
            "minute_mismatch",
            "from_minutes",
            "api_overlap",
            "api_mismatch",
            "from_api",
            "remaining",
        ],
    )
    a.to_csv(TABLE / "premium_gaps.csv", index=False)
    print(a.sum(numeric_only=True).to_dict(), flush=True)


if __name__ == "__main__":
    recover()
