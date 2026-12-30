"""Forensic checks using only the already supplied five dates.

An exhaustive outcome table for 2**5 decisions is a constraint on the
unsupplied actions. It must not be used to set a coefficient or change a trade.
"""

from dataclasses import replace
from itertools import product
import io
import json
import hashlib
import zipfile
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.csv as pac
from common import T, csv, get, cache_bytes
from sim import run, stats, schedule, when, confirmation
from venue_sources import DIR
from venue_market import Venue
from venue_trades import chunks, kind_name
from december import LISTED, KEY, charges
from baselines import orders


class OkxCheck(Venue):
    def request(self, s, i, side):
        if i not in self.bytime[s]:
            add_window(self, s, i)
        return super().request(s, i, side)


def add_window(m, s, t):
    """The delayed judgment 14:06 plus six minutes needs a 14:12 tape."""
    if t in m.bytime[s]:
        return
    f = DIR / f"okx_{s}_extra_{t}.npz"
    if not f.exists():
        archive_day = (
            pd.Timestamp(when(t) + 28800000, unit="ms", tz="UTC").date().isoformat()
        )
        meta = json.loads(
            chunks(kind_name("okx", s, False, archive_day))[1].read_bytes()
        )
        assert (
            not meta["reversed"]
            and not meta["id_nonascending"]
            and not meta["duplicates"]
        )
        src = meta["files"][0]
        payload = get(src["url"], timeout=160)
        assert hashlib.sha256(payload).hexdigest() == src["sha256"]
        take = []
        types = {
            "created_time": pa.int64(),
            "price": pa.float64(),
            "size": pa.float64(),
            "side": pa.string(),
        }
        with zipfile.ZipFile(io.BytesIO(payload)) as z:
            with z.open(z.namelist()[0]) as data:
                it = pac.open_csv(
                    data,
                    read_options=pac.ReadOptions(use_threads=False, block_size=1 << 20),
                    convert_options=pac.ConvertOptions(
                        include_columns=list(types), column_types=types
                    ),
                )
                for batch in it:
                    ts = batch.column(0).to_numpy()
                    if not len(ts):
                        continue
                    if ts[0] >= when(t) + 62000:
                        break
                    if ts[-1] < when(t):
                        continue
                    a, b = np.searchsorted(ts, [when(t), when(t) + 62000])
                    q = batch.column(2).to_numpy()[a:b] * meta["mult"]
                    buy = batch.column(3).to_numpy(zero_copy_only=False)[a:b] == "buy"
                    take.append(
                        np.column_stack(
                            [
                                ts[a:b],
                                batch.column(1).to_numpy()[a:b],
                                np.where(buy, q, -q),
                            ]
                        )
                    )
        out = io.BytesIO()
        np.savez_compressed(out, values=np.concatenate(take))
        cache_bytes(f, out.getvalue())
    values = np.load(f)["values"]
    m.bytime[s][t] = values[:, 0].astype("i8"), values[:, 1], values[:, 2]


def explore(m, scores):
    rows = []
    for flags in product([0, 1], repeat=5):
        seq = "".join(map(str, flags))
        for mode in ["base", "joint", "joint_moving"]:
            cfg = charges("okx", "base" if mode == "base" else "joint")
            plans = []
            for row, flag in zip(scores.itertuples(), flags, strict=True):
                p = schedule(row, "F", flag)
                if mode == "joint_moving":
                    p = replace(
                        p, judgment=p.judgment + 5, duration=480 if flag else 246
                    )
                plans.append(p)
            t, _ = run(m, plans, cfg, risk=True)
            data = stats(t, "dec")
            key = t.loc[t.date == KEY].iloc[0]
            rows.append(
                dict(
                    flags="d" + seq,
                    case=mode,
                    net=data["net"],
                    dd=data["mtm_dd"],
                    mid_dd=data["mid_dd"],
                    key=key.net,
                    early=key.extend == 0,
                )
            )
    return pd.DataFrame(rows)


def summarize(m, data):
    roll = []
    for row in data.itertuples():
        a, b, yes = confirmation(m, row, 5)
        roll.append(
            dict(
                date=row.date,
                asset=row.asset,
                side=row.side,
                dual=row.dual,
                shifted=int(yes),
                new_perp=a,
                new_spot=b,
                F=row.F,
                F_bp=row.F_bp,
            )
        )
    return pd.DataFrame(roll)


def run_checks():
    m = OkxCheck("okx")
    all_scores = pd.read_csv(T / "dec_okx_scores.csv", float_precision="round_trip")
    scores = all_scores[all_scores.given].copy()
    assert scores.date.tolist() == list(LISTED)
    for r in scores.itertuples():
        add_window(m, r.asset, r.t + 252)
        print("extra", r.date, flush=True)
    roll = summarize(m, scores)
    x = explore(m, scores)
    x["dual_start"] = "d" + "".join(roll.dual.astype(str))
    x["dual_moving"] = "d" + "".join(roll.shifted.astype(str))
    x["ownF"] = "d" + "".join(roll.F.astype(int).astype(str))
    csv(roll, "dec_okx_shift.csv")
    csv(x, "dec_okx_possibilities.csv")
    cols = ["flags", "case", "net", "key", "dd", "mid_dd"]
    print(roll.to_string(index=False), flush=True)
    print(
        x.loc[
            (x["flags"] == x.dual_start)
            | (x["flags"] == x.dual_moving)
            | (x["flags"] == x.ownF)
            | x.net.round(2).isin([10.99, -7.09, 75.53]),
            cols,
        ]
        .round(5)
        .to_string(index=False),
        flush=True,
    )
    # Exact small-sample constraint only. No predictive use.
    # Restrict the search to this already published forensic example.
    bounds = x.pivot(index="flags", columns="case", values="net").round(2)
    implied = bounds.index[(bounds.base == 10.99) & (bounds.joint_moving == -7.09)]
    assert len(implied) == 1
    examples = []
    for mode in ("base", "joint_moving"):
        for note, code in [
            ("dual", x.dual_start.iloc[0] if mode == "base" else x.dual_moving.iloc[0]),
            ("F_implied", implied[0]),
        ]:
            q = []
            for row, digit in zip(scores.itertuples(), code[1:], strict=True):
                p = schedule(row, "F", int(digit))
                if mode == "joint_moving":
                    p = replace(
                        p, judgment=p.judgment + 5, duration=480 if int(digit) else 246
                    )
                q.append(p)
            t, e = run(
                m,
                q,
                charges("okx", "base" if mode == "base" else "joint"),
                risk=True,
                details=True,
            )
            assert (
                abs(
                    t.net.sum()
                    - x.loc[(x["flags"] == code) & (x.case == mode), "net"].iloc[0]
                )
                < 1e-8
            )
            examples.append(e.assign(interpretation=note, case=mode, flags=code))
    csv(pd.concat(examples, ignore_index=True), "dec_okx_diagnostic_events.csv.gz")
    tests = []
    for case in ["base", "joint"]:
        for r in ["M2_dual", "M2_F", "M2_8"]:
            signal = scores.assign(accept=True)
            q = orders(signal, r)
            for lag in (0, 500, 2000):
                m.lag = lag
                for frac in (0.01, 0.005, 0.001):
                    m.fraction = frac
                    a, _ = run(m, q, charges("okx", case), risk=True)
                    v = stats(a, "dec")
                    v.pop("cagr", None)
                    tests.append(
                        dict(rule=r, case=case, lag=lag, participation=frac, **v)
                    )
    csv(tests, "dec_okx_capacity.csv")


if __name__ == "__main__":
    run_checks()
