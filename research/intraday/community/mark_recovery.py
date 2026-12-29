"""Fill *missing* USDⓈ-M mark bars only, recording two public sources.

No signals or orders use mark bars as transaction prices. Original valid
rows always win. Recovery uses the signed-off day archive, then the
exchange's historical markPriceKlines API. Unresolved cells stay missing.
"""

from __future__ import annotations

from datetime import date, timedelta
import argparse
import hashlib
import http.client
import json
import time
import urllib.request
import numpy as np
import pandas as pd
from public_data import CACHE, SRC, T, D0, D1, acquire, epoch_ms, monthdays, sha
from bars import single

ROOT = CACHE / "markfix"
API = "https://fapi.binance.com/fapi/v1/markPriceKlines"


def fingerprint(rec):
    return hashlib.sha256(np.ascontiguousarray(rec, dtype="<f8").tobytes()).hexdigest()


def select(original, daily, public):
    assert original.shape == daily.shape == public.shape == (1440, 4)
    out = original.copy()
    missing = ~np.isfinite(original[:, 0])
    d = np.isfinite(daily[:, 0])
    a = np.isfinite(public[:, 0])
    available = d & a
    delta = np.abs(daily[available] - public[available])
    conflict = (delta > 1e-8).any(1)
    first = missing & d
    second = missing & ~d & a
    out[first] = daily[first]
    out[second] = public[second]
    return out, dict(
        missing=int(missing.sum()),
        archive=int(d.sum()),
        api=int(a.sum()),
        overlap=int(available.sum()),
        conflicts=int(conflict.sum()),
        max_delta=float(delta.max(initial=0)),
        conflicting_holes=int((conflict & missing[available]).sum()),
        monthly_conflicts=int((np.abs(original - daily) > 1e-8).any(1).sum()),
        daily_used=int(first.sum()),
        api_used=int(second.sum()),
        remaining=int((missing & ~(d | a)).sum()),
    )


def fetch_api(symbol, d):
    t = epoch_ms(d)
    f = ROOT / f"{symbol}_{d}.json"
    url = f"{API}?symbol={symbol}&interval=1m&startTime={t}&endTime={t + 86_399_999}&limit=1500"
    if not f.exists():
        for i in range(5):
            try:
                with urllib.request.urlopen(url, timeout=60) as res:
                    body = res.read()
                assert isinstance(json.loads(body), list)
                f.write_bytes(body)
                time.sleep(0.35)
                break
            except (OSError, ValueError, http.client.IncompleteRead) as e:
                if i == 4 or getattr(e, "code", None) in (403, 451):
                    raise
                time.sleep(2**i)
    y = json.loads(f.read_bytes())
    a = np.full((1440, 4), np.nan)
    for row in y:
        i, rem = divmod(row[0] - t, 60_000)
        assert not rem and 0 <= i < 1440 and row[6] + 1 - row[0] == 60_000
        o, h, lw, c = map(float, row[1:5])
        assert (
            np.isnan(a[i, 0])
            and 0 < lw <= min(o, c) <= max(o, c) <= h
            and np.isfinite(h)
        )
        a[i] = o, h, lw, c
    return a, dict(rest_bytes=f.stat().st_size, rest_sha=sha(f), rest_url=url)


def day(symbol, d, monthly):
    try:
        rec = acquire("mark1", symbol, str(d))
        y, _ = single("mark1", symbol, str(d), repair=False)
    except urllib.error.HTTPError as e:
        if e.code != 404:
            raise
        rec = dict(url=e.url, bytes=0, sha256="absent")
        y = np.full((1440, 4), np.nan)
    official, proof = fetch_api(symbol, d)
    z, report = select(monthly, y, official)
    return z, dict(
        symbol=symbol,
        day=str(d),
        **report,
        daily_url=rec["url"],
        daily_sha=rec["sha256"],
        daily_bytes=rec["bytes"],
        **proof,
    )


def collect():
    ROOT.mkdir(exist_ok=True, parents=True)
    records = []
    audit = []
    for symbol in ("BTCUSDT", "ETHUSDT", "BTCUSDC", "ETHUSDC"):
        first = D0 if symbol.endswith("USDT") else date(2024, 1, 1)
        for tag in monthdays(first, D1):
            values, stat = single("mark1", symbol, tag, repair=False)
            missing = ~np.isfinite(values[:, 0])
            holes = np.flatnonzero(missing)
            days = np.unique(holes // 1440)
            for i in days:
                d = date.fromisoformat(tag + "-01") + timedelta(days=int(i))
                ix = slice(i * 1440, (i + 1) * 1440)
                values[ix], proof = day(symbol, d, values[ix])
                records.append(proof)
                print(
                    symbol,
                    d,
                    *(
                        proof[k]
                        for k in (
                            "missing",
                            "daily_used",
                            "api_used",
                            "remaining",
                            "conflicts",
                        )
                    ),
                    flush=True,
                )
            data = np.column_stack([holes, values[holes]])
            if holes.size:
                np.save(ROOT / f"{symbol}_{tag}.npy", data)
            extra = (missing & np.isfinite(values[:, 0])).sum()
            audit.append(
                dict(
                    **stat,
                    affected_days=len(days),
                    used=extra,
                    remaining=stat["missing"] - extra,
                    fingerprint=fingerprint(data),
                )
            )
        print(symbol, "complete", flush=True)
    assert len(audit) == 2 * (71 + 35)
    pd.DataFrame(audit).to_csv(T / "mark_coverage.csv", index=False)
    pd.DataFrame(records).to_csv(SRC / "mark_recovery.csv", index=False)


def augment(s, tag, grid):
    # This file is reconstructed by collect() from official, public URLs.
    path = ROOT / f"{s}_{tag}.npy"
    if not path.exists():
        raise FileNotFoundError(f"{path}: run python3 mark_recovery.py first")
    source = pd.read_csv(T / "mark_coverage.csv", dtype={"tag": str})
    record = source.loc[(source.symbol == s) & (source.tag == tag)].iloc[0]
    part = np.load(path, allow_pickle=False)
    assert fingerprint(part) == record.fingerprint
    idx = np.flatnonzero(~np.isfinite(grid[:, 0]))
    assert np.array_equal(idx, part[:, 0])
    assert np.count_nonzero(np.isfinite(part[:, 1])) == record.used
    grid[idx] = part[:, 1:]
    return int(record.used)


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    collect()
