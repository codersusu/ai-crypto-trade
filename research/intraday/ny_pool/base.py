"""Shared file and calendar conventions. All code after extract runs offline."""

import gzip
import hashlib
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
SRC, OUT, TEMP = (HERE / q for q in ["sources", "tables", "cache"])
CAL = pd.date_range("2021-01-01", "2026-11-30")
TRADE_DAYS = CAL[CAL.weekday < 5]
N = 36
HOURS = (4, 7, 8)
PERIODS = {
    "all": (0, len(CAL)),
    "early": (0, 1461),
    "late": (1461, len(CAL)),
    "since23": (730, len(CAL)),
}
YEARS = {
    str(y): (int((CAL.year < y).sum()), int((CAL.year <= y).sum()))
    for y in range(2021, 2027)
}
START_CASH = 1000.0
MAJORS = ("BTC", "ETH")
BP = 1e-4


def frame(path):
    return pd.read_csv(
        path, keep_default_na=False, na_values=[""], float_precision="round_trip"
    )


def save(x, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    opt = dict(index=False, lineterminator="\n")
    if path.suffix == ".gz":
        with (
            path.open("wb") as f,
            gzip.GzipFile(
                filename="", fileobj=f, mode="wb", mtime=0, compresslevel=5
            ) as z,
        ):
            x.to_csv(z, **opt)
    else:
        x.to_csv(path, **opt)


def read(name, where=OUT):
    p = where / (name + ".csv")
    return frame(p if p.exists() else str(p) + ".gz")


def digest(p):
    with open(p, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def opens():
    x = read("opens", SRC)
    assert len(x) == len(TRADE_DAYS) * N and (x.index == x.oid).all()
    return x
