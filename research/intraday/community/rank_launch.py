"""Restart the known decision family only after verifiable public evidence.

The minute paths are controls for selection. All accounts start flat. The
minute model has its own sizing and fill mechanics and is not promoted to an
executable strategy by any of these checks.
"""

from datetime import date, timedelta
import hashlib
import numpy as np
import pandas as pd

from rank_days import Account, CAL, N, CASES, new_floors, signal
from rank_family import BASE, REF, HOME, install, GROUPS, SRC
from market import csv
from public_data import T


EVIDENCE = {"ccxt": "2024-05-12", "postman": "2025-03-26", "sdk": "2025-07-17"}


def starts():
    return {
        label: CAL.get_loc(pd.Timestamp(date.fromisoformat(proof) + timedelta(days=1)))
        for label, proof in EVIDENCE.items()
    }


def path(label, fraction):
    return HOME / f"launch_{label}_{fraction}.npy"


def controls(a, fraction, label, first):
    original = signal("BASIS")
    plan = np.zeros_like(original, order="C")
    values = np.empty((len(REF), N - first), dtype="f8")
    details = []
    for i, triplet in enumerate(REF):
        for rank in triplet:
            plan[:, rank - 1] = original[:, rank - 1]
        ledger, _ = a.run(plan, 240, first=first, case=CASES["standard"])
        for rank in triplet:
            plan[:, rank - 1] = 0
        values[i] = ledger.nav.to_numpy()
        end = values[i, -1]
        details.append(
            dict(
                period=label,
                fraction=fraction,
                triplet=i,
                rank1=triplet[0],
                rank2=triplet[1],
                rank3=triplet[2],
                reference=int(triplet == BASE),
                final=end,
                cagr=(end / 1000) ** (365 / (N - first)) - 1,
                stress=ledger.stress_dd.max(),
                entries=int(ledger.opened.sum()),
                exposure=ledger.max_exposure.max(),
                residual=ledger.open_end.iloc[-1],
                forced=ledger.forced.sum(),
                penalty=ledger.penalty.sum(),
            )
        )
        if i in (0, 99, len(REF) - 1) or (i + 1) % 1000 == 0:
            print(label, fraction, i + 1, flush=True)
    assert np.isfinite(values).all() and (values > 0).all() and not np.any(plan)
    np.save(path(label, fraction), values, allow_pickle=False)
    return pd.DataFrame(details)


def main():
    HOME.mkdir(parents=True, exist_ok=True)
    a = Account()
    a.rules[:, 1] = new_floors(a.z)
    assert set(a.z.symbol.to_numpy()[a.ranks[:, :2]].ravel()) == {"BTC", "ETH"}
    original = SRC.read_bytes()
    summaries = []
    pieces = []
    for pct in GROUPS:
        digest = hashlib.sha256(original).hexdigest() if pct == 5 else install(a)
        for label, first in starts().items():
            f = controls(a, pct, label, first)
            pieces.append(f)
            ref = f[f.reference == 1].iloc[0]
            summaries.append(
                dict(
                    period=label,
                    publication=EVIDENCE[label],
                    start=CAL[first].date(),
                    last=CAL[-1].date(),
                    days=N - first,
                    fraction=pct,
                    ledger_sha256=digest,
                    groups=len(f),
                    positive=int((f.final > 1000).sum()),
                    median=f.final.median(),
                    reference_final=ref.final,
                    above=int((f.final > ref.final + 1e-8).sum()),
                    forced=int((f.forced > 0).sum()),
                    excess=int((f.exposure > 1).sum()),
                )
            )
            print(summaries[-1], flush=True)
    assert SRC.read_bytes() == original
    csv(pd.concat(pieces, ignore_index=True), T / "rank_launch_controls.csv.gz")
    csv(pd.DataFrame(summaries), T / "rank_launch_comparison.csv")


if __name__ == "__main__":
    main()
