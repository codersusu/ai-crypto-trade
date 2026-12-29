"""Reconstruct the full set of overlapping base and wider minute portfolios.

Re-use only the original exchange engine. The wider-budget variant changes a
single sizing expression on a private copy and never writes to the original.
"""

import ctypes
import hashlib
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import pandas as pd

from rank_limits import BASE, REF, summary
from rank_days import L, N, Account, CASES, signal, new_floors
from public_data import T, CACHE
from market import csv
from replay import SRC

HOME = CACHE / "rank_family"
ORIGINAL = "double budget=min(.05*prev,.40*prev-used);"
VARIANT = "double budget=min(.25*prev,.75*prev-used);"
GROUPS = (5, 25)


def variant(original):
    assert original.count(ORIGINAL) == 1
    return original.replace(ORIGINAL, VARIANT)


def install(account):
    src = SRC.read_text()
    content = variant(src)
    assert src == content.replace(VARIANT, ORIGINAL)
    with tempfile.TemporaryDirectory(dir=HOME) as tmp:
        target = Path(tmp) / "budget.so"
        source = target.with_suffix(".cpp")
        source.write_text(content)
        subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-Wall",
                "-Wextra",
                "-pedantic",
                "-O3",
                "-shared",
                "-fPIC",
                str(source),
                "-o",
                str(target),
            ],
            check=True,
        )
        other = ctypes.CDLL(str(target)).replay
        other.argtypes = account.lib.argtypes
        other.restype = account.lib.restype
        account.lib = other
    assert SRC.read_text() == src
    return hashlib.sha256(content.encode()).hexdigest()


def portfolios(a, fraction):
    source = signal("BASIS")
    plan = np.zeros_like(source, order="C")
    bank = {k: source[:, k - 1].copy() for k in range(3, 37)}
    curves = np.empty((len(REF), N), dtype="f8")
    rows = []
    for i, triplet in enumerate(REF):
        for k in triplet:
            plan[:, k - 1] = bank[k]
        account, _ = a.run(plan, 240, case=CASES["standard"])
        for k in triplet:
            plan[:, k - 1] = 0
        curves[i] = account.nav.to_numpy()
        original = triplet == BASE
        first = curves[i, L - 1]
        end = curves[i, -1]
        rows.append(
            dict(
                rank1=triplet[0],
                rank2=triplet[1],
                rank3=triplet[2],
                source=original,
                final=end,
                stress=account.stress_dd.max(),
                pre=first / 1000 - 1,
                later=end / first - 1,
                whole=end / 1000 - 1,
                entries=int(account.opened.sum()),
                days=int((account.opened > 0).sum()),
                exposure=account.max_exposure.max(),
                residual=account.open_end.iloc[-1],
                worst_margin=account.worst_margin.min(),
                forced=account.forced.sum(),
                penalty=account.penalty.sum(),
            )
        )
        if (i + 1) % 500 == 0 or i in (0, 99, len(REF) - 1):
            print(fraction, i + 1, flush=True)
    data = pd.DataFrame(rows)
    assert np.isfinite(curves).all() and (curves > 0).all()
    if fraction == 5:
        ref = pd.read_csv(T / "rank_triplets.csv.gz")
        pd.testing.assert_frame_equal(
            data[ref.columns],
            ref,
            check_dtype=False,
            check_exact=False,
            rtol=1e-10,
            atol=2e-8,
        )
    np.save(HOME / f"nav_{fraction}.npy", curves, allow_pickle=False)
    return data


def main():
    HOME.mkdir(parents=True, exist_ok=True)
    a = Account()
    a.rules[:, 1] = new_floors(a.z)
    original = SRC.read_bytes()
    records = []
    for pct in GROUPS:
        digest = hashlib.sha256(original).hexdigest() if pct == 5 else install(a)
        df = portfolios(a, pct)
        print(df.loc[df.source].to_string(index=False), flush=True)
        records.append(summary(df).assign(fraction=pct, ledger_sha256=digest))
        csv(df, T / f"rank_family_{pct}.csv.gz")
    assert SRC.read_bytes() == original
    csv(pd.concat(records), T / "rank_family_distribution.csv")


if __name__ == "__main__":
    main()
