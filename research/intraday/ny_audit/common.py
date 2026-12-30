"""Independent New York replication. Public data only, no account configuration."""

import hashlib
import threading
import time
from pathlib import Path
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent
OLD = ROOT.parent / "community"
CACHE = ROOT / "cache"
T = ROOT / "tables"
SRC = ROOT / "sources"
NY = "America/New_York"
WARM = pd.Timestamp("2020-02-01", tz="UTC")
START = pd.Timestamp("2021-01-01", tz="UTC")
END = pd.Timestamp("2026-12-01", tz="UTC")
DEC = pd.Timestamp("2026-12-29", tz="UTC")
MAJORS = ("BTC", "ETH")
SIDE = ("BNB", "XRP", "LTC", "ADA")
for directory in (CACHE, T, SRC):
    directory.mkdir(exist_ok=True, parents=True)


def ms(t):
    return int(pd.Timestamp(t).value // 1000000)


def minute(t):
    return (ms(t) - ms(WARM)) // 60000


def instant(i):
    return WARM + pd.Timedelta(minutes=int(i))


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def csv(frame, name, folder=T):
    """Portable CSV with fixed precision and gzip timestamps."""
    ext = name.endswith(".gz")
    df = frame if isinstance(frame, pd.DataFrame) else pd.DataFrame(frame)
    df.to_csv(
        folder / name,
        index=False,
        lineterminator="\n",
        float_format="%.15g",
        compression={"method": "gzip", "mtime": 0, "compresslevel": 6} if ext else None,
    )


_local = threading.local()


def get(url, attempts=5, timeout=45, headers=None):
    if not url.startswith("https://"):
        raise ValueError(url)
    if not hasattr(_local, "http"):
        _local.http = requests.Session()
        _local.http.headers["User-Agent"] = "Open research historical-data reader"
    for i in range(attempts):
        try:
            r = _local.http.get(url, timeout=timeout, headers=headers)
            if r.status_code == 429:
                time.sleep(min(180, max(3, int(r.headers.get("Retry-After", "8")))))
            r.raise_for_status()
            if r.content:
                return r.content
            raise IOError("empty reply")
        except (OSError, requests.RequestException) as e:
            status = getattr(getattr(e, "response", None), "status_code", None)
            if status in (400, 401, 403, 404, 410, 451) or i + 1 == attempts:
                raise
            time.sleep(min(60, 2**i))


def cache_bytes(p, raw):
    p.parent.mkdir(parents=True, exist_ok=True)
    part = p.with_suffix(p.suffix + ".part")
    part.write_bytes(raw)
    part.replace(p)


def clean_url(u):
    return u.replace(" ", "%20")
