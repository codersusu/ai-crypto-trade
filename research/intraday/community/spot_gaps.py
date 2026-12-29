"""Classify suspect spot minutes using separate official day and REST data.
Do not turn maintenance outages or irregular bars into executable quotes.
"""

from __future__ import annotations

import argparse
from datetime import date, timedelta
import http.client
import json
import time
import urllib.request
import numpy as np
import pandas as pd
from public_data import CACHE, SRC, T, acquire, epoch_ms, sha
from market import csv
from bars import single

ROOT = CACHE / "spot_gaps"
API = "https://data-api.binance.vision/api/v3/klines"
RESUMPTION = {
    "2021-02-11": ("05:00", "aad7639a0ed9424bad585b508a61a433"),
    "2021-03-06": ("03:30", "089d56ca6d0c4d66b6e2d4ee065e2b19"),
    "2021-04-20": ("04:30", "1ff4855808344ad49265ea14a03b32bb"),
    "2021-04-25": ("08:45", "8acdc6f4ce0e43c6a402475d35ce41ac"),
    "2021-08-13": ("06:30", "3ef1861772a44c67acc2c9f5ec9f87e4"),
    "2021-09-29": ("09:00", "f72eb94584fa47a586127ff5149ef83c"),
    "2023-03-24": ("14:00", "813a31506e9f478ea8c1058b425df87a"),
}


def query(s, d, x, y):
    base = epoch_ms(d)
    f = ROOT / f"{s}_{d}_{x}_{y}.json"
    url = f"{API}?symbol={s}&interval=1m&startTime={base + 60000 * x}&endTime={base + 60000 * y - 1}&limit=1000"
    if not f.exists():
        for i in range(5):
            try:
                with urllib.request.urlopen(url, timeout=60) as res:
                    raw = res.read()
                assert isinstance(json.loads(raw), list)
                f.write_bytes(raw)
                time.sleep(0.25)
                break
            except (OSError, ValueError, http.client.IncompleteRead) as e:
                if i == 4 or getattr(e, "code", None) in (403, 451):
                    raise
                time.sleep(2**i)
    status = np.zeros(1440, dtype="i1")
    rows = json.loads(f.read_bytes())
    for a in rows:
        k, rem = divmod(a[0] - base, 60000)
        assert not rem and x <= k < y and status[k] == 0
        o, h, lw, c = map(float, a[1:5])
        ok = (
            a[6] - a[0] == 59999
            and 0 < lw <= min(o, c) <= max(o, c) <= h
            and 0 <= float(a[9]) <= float(a[5]) + 1e-7
            and 0 <= float(a[10]) <= float(a[7]) + 1e-5
        )
        status[k] = 1 if not ok else (2 if float(a[5]) == 0 else 3)
    return status, dict(rest_bytes=f.stat().st_size, rest_sha=sha(f), url=url)


def verify(s, d, z):
    missing = ~np.isfinite(z[:, 0])
    holes = np.flatnonzero(missing)
    left = max(0, holes[0] - 5)
    right = min(1440, holes[-1] + 6)
    assert right - left <= 1000
    rest, ref = query(s, d, left, right)
    try:
        row = acquire("spot", s, str(d))
        day, stats = single("spot", s, str(d))
    except urllib.error.HTTPError as ex:
        if ex.code != 404:
            raise
        day = np.full_like(z, np.nan)
        row = dict(url=ex.url, bytes=0, sha256="absent")
        stats = dict(invalid=0)
    present = np.isfinite(day[:, 0])
    after = np.flatnonzero((np.arange(1440) > holes[-1]) & (z[:, 4] > 0))
    resume, code = RESUMPTION.get(str(d), ("", ""))
    source = dict(
        symbol=s,
        day=str(d),
        daily_url=row["url"],
        daily_bytes=row["bytes"],
        daily_sha=row["sha256"],
        **ref,
    )
    quality = dict(
        symbol=s,
        day=str(d),
        start=int(holes[0]),
        end=int(holes[-1] + 1),
        missing=len(holes),
        restored_daily=int(np.count_nonzero(missing & present)),
        daily_invalid=stats["invalid"],
        rest_none=int((rest[holes] == 0).sum()),
        rest_invalid=int((rest[holes] == 1).sum()),
        rest_empty=int((rest[holes] == 2).sum()),
        rest_with_trades=int((rest[holes] == 3).sum()),
        stated_utc=resume,
        first_trade_utc=(
            f"{after[0] // 60:02d}:{after[0] % 60:02d}" if len(after) else ""
        ),
        notice=code,
    )
    return quality, source


def run():
    ROOT.mkdir(exist_ok=True, parents=True)
    stats = []
    sources = []
    for f in ("spot_clock.csv", "eth_spot_clock.csv"):
        grid = pd.read_csv(T / f)
        for r in grid.loc[grid.missing > 0].itertuples():
            z, check = single("spot", r.symbol, r.tag)
            assert check["missing"] == r.missing
            for i in np.flatnonzero((~np.isfinite(z[:, 0])).reshape(-1, 1440).any(1)):
                d = date.fromisoformat(r.tag + "-01") + timedelta(days=int(i))
                result, src = verify(r.symbol, d, z[i * 1440 : (i + 1) * 1440])
                stats.append(result)
                sources.append(src)
                print(
                    r.symbol,
                    d,
                    result["missing"],
                    result["rest_with_trades"],
                    flush=True,
                )
    csv(pd.DataFrame(stats), T / "spot_gaps.csv")
    csv(pd.DataFrame(sources), SRC / "spot_gaps.csv")


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    run()
