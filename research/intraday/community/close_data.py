"""Independent public USD spot comparison. Clock-based diagnostics only."""

from datetime import date
import gzip
import json
import time
import urllib.request
import numpy as np
import pandas as pd

from public_data import D1, CACHE, SRC, epoch_ms, sha
from market import csv
from usd_check import iso, decode

BEGIN = date(2013, 1, 1)
LEFT = epoch_ms(BEGIN - date.resolution) // 1000
RIGHT = epoch_ms(D1) // 1000
STEP = 1800
OUT = CACHE / "bitstamp"


def get(t, end):
    url = (
        "https://www.bitstamp.net/api/v2/ohlc/btcusd/?step=1800"
        + f"&limit={(end - t) // STEP}&start={t}&end={end - STEP}"
    )
    p = OUT / f"{t}.json.gz"
    if not p.exists():
        for trial in range(6):
            try:
                req = urllib.request.Request(
                    url,
                    headers={
                        "User-Agent": "AITradeLab/1.0 (public market data study; +https://github.com/codersusu/ai-trade-lab)"
                    },
                )
                with urllib.request.urlopen(req, timeout=40) as f:
                    data = f.read()
                a = decode("Bitstamp", json.loads(data))
                if not len(a):
                    raise ValueError(url)
                p.write_bytes(gzip.compress(data, mtime=0))
                break
            except (OSError, ValueError, KeyError) as e:
                if trial == 5 or getattr(e, "code", None) in (403, 451):
                    raise
                time.sleep(60 if getattr(e, "code", None) == 429 else 2 ** (trial + 1))
        time.sleep(0.8)
    return decode("Bitstamp", json.loads(gzip.decompress(p.read_bytes()))), url, p


def read(publish=False):
    OUT.mkdir(exist_ok=True, parents=True)
    records = []
    n = (RIGHT - LEFT) // STEP
    x = np.full((n, 5), np.nan)
    conflict = np.zeros(n, dtype=bool)
    part = 86400 * 20
    for i, t in enumerate(range(LEFT, RIGHT, part)):
        end = min(t + part, RIGHT)
        z, url, p = get(t, end)
        keep = (z[:, 0] >= t) & (z[:, 0] < end)
        y = z[keep]
        ident = ((y[:, 0] - LEFT) // STEP).astype(int)
        assert np.all(y[:, 0] == LEFT + ident * STEP)
        invalid = 0
        for j, r in zip(ident, y[:, 1:], strict=True):
            o, h, low, c, v = r
            if not (
                np.isfinite(r).all()
                and h >= max(o, c)
                and 0 < low <= min(o, c)
                and v >= 0
            ):
                invalid += 1
                continue
            if np.isfinite(x[j, 0]) and not np.array_equal(x[j], r):
                conflict[j] = True
            x[j] = r
        q = slice((t - LEFT) // STEP, (end - LEFT) // STEP)
        records.append(
            dict(
                start=iso(t),
                stop=iso(end),
                url=url,
                sha256=sha(p),
                rows=len(z),
                outside=int((~keep).sum()),
                invalid=invalid,
                conflict=conflict[q].sum(),
                missing=int(np.isnan(x[q, 3]).sum()),
                empty=int((x[q, 4] == 0).sum()),
            )
        )
        if i % 20 == 0 and publish:
            print(i, iso(t), len(y), flush=True)
    x[conflict] = np.nan
    if publish:
        csv(pd.DataFrame(records), SRC / "closing_bitstamp.csv")
    assert len(x) == ((D1 - BEGIN).days + 1) * 48
    return x


if __name__ == "__main__":
    read(True)
