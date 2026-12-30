"""Previous V5 closes versus delayed same-aggressor turnover on Bybit."""

import json
import numpy as np
import pandas as pd
from common import SRC, T, ms, csv, digest
from tape_price import Participation
from tape_proof import prefix
from bybit_check import Bybit, alignment, test
from bywindow import CODE, days, files, read
from sim import when


class Replay(Participation, Bybit):
    def __init__(self):
        super().__init__()
        self.reset()
        self.bytime = {s: {} for s in self.bars}
        evidence = []
        records = pd.read_csv(SRC / "bybit_window.csv.gz").set_index(["asset", "date"])
        for d in days().itertuples():
            j, p = files(d)
            rec = json.loads(j.read_bytes())
            assert rec["parser"] == CODE and rec["sha_out"] == digest(p)
            assert records.loc[(d.asset, d.date), "sha256"] == rec["sha256"]
            assert rec["side"] == d.side and rec["t"] == d.t
            bars, trades = read(p)
            t = when(d.t) + trades["offset"].astype("i8")
            assert np.all(np.diff(t) >= 0)
            for k in {1, 6, 241, 242, 246, 247, 421, 426, 481, 486}:
                for step in range(1 if k < 10 else 4):
                    self.bytime[d.asset][d.t + k + step] = (
                        t,
                        trades["price"],
                        trades["qty"],
                    )
            a = self.bars[d.asset]
            i = (when(d.t) - ms(d.date)) // 60000
            for window, left, right in [
                ("signal", -35, 0),
                ("entry", 1, 2),
                ("exits", 241, 487),
                ("day", -i, 1440 - i),
            ]:
                region = slice(d.t + left, d.t + right)
                z = bars[i + left : i + right]
                o = a["o"][region]
                active = z[:, 2] > 0
                close = np.abs(z[:, 1] - a["c"][region]) > 1e-8
                volume = np.abs(z[:, 2] - a["v"][region]) > 1e-6
                if window == "signal":
                    assert active.all() and not close.any(), d
                evidence.append(
                    dict(
                        asset=d.asset,
                        date=d.date,
                        window=window,
                        minutes=len(z),
                        absent=(~active).sum(),
                        real_open=((abs(z[:, 0] - o) > 1e-8) & active).sum(),
                        previous=(
                            abs(a["c"][d.t + left - 1 : d.t + right - 1] - o) > 1e-8
                        ).sum(),
                        close=close.sum(),
                        volume=volume.sum(),
                        rpi=z[:, 4].sum(),
                        turnover=z[:, 3].sum(),
                    )
                )
        csv(evidence, "byfills_evidence.csv.gz")

    def quote(self, asset, minute, side, requested, step, case):
        data = self.request(asset, minute, side)
        units, px, vol, stamp = super().quote(
            asset, minute, side, requested, step, case
        )
        if units < requested and len(data[3]):
            assert data[3][-1] < 500000, "truncated capacity"
        return units, px, vol, stamp


def proofs(m):
    frame = pd.read_csv(T / "byfills_events.csv.gz")
    proof = []
    for r in frame[frame.action.isin(["open", "close"])].itertuples(index=False):
        result = prefix(m, r)
        minute = (result["arrival_ms"] - when(0) - 500) // 60000
        o = m.bars[r.asset]["o"][minute]
        proof.append(
            dict(
                venue="bybit",
                selection=r.signal_source,
                period=r.period,
                rule=r.rule,
                case=r.case,
                date=r.date,
                asset=r.asset,
                action=r.action,
                side=r.side,
                time_ms=r.time_ms,
                qty=r.qty,
                px=r.px,
                v5_open=o,
                adverse_bp=(r.px / o - 1) * r.side * 10000,
                **result,
            )
        )
    csv(proof, "byfills_proof.csv.gz")


if __name__ == "__main__":
    m = Replay()
    test(m, *alignment(m), tape=True)
    proofs(m)
