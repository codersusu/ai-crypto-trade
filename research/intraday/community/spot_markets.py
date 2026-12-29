"""Public USDⓈ-M and spot minute grids starting at 2021-01-01. No holdout."""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import numpy as np
import pandas as pd
from public_data import D0, D1, monthdays, SRC, T, acquire
from bars import single

MONTHS = monthdays(D0, D1)
MINUTES = (D1 - D0).days * 1440
SYMBOLS = ("BTCUSDT", "ETHUSDT")


def collect():
    with cf.ThreadPoolExecutor(2) as pool:
        rows = list(pool.map(lambda m: acquire("spot", "ETHUSDT", m), MONTHS))
    assert len(rows) == len(MONTHS) == 71
    pd.DataFrame(rows).to_csv(SRC / "eth_spot.csv", index=False)


def prices(symbol, kind="spot"):
    columns = 4 if kind == "mark1" else 6
    matrix = np.empty((MINUTES, columns))
    audit = []
    i = 0
    for m in MONTHS:
        chunk, row = single(kind, symbol, m)
        matrix[i : i + len(chunk)] = chunk[:, :columns]
        i += len(chunk)
        audit.append(row)
    assert i == MINUTES
    if symbol == "ETHUSDT" and kind == "spot":
        pd.DataFrame(audit).to_csv(T / "eth_spot_clock.csv", index=False)
    return np.ascontiguousarray(matrix)


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    collect()
    prices("ETHUSDT")
