"""Second, independent Python ledger and one-minute mark range calculations.
Verify entry sizing, per-exit integer lots, settlement quantities and final cash.
"""

import math

import numpy as np
import pandas as pd

from account import IDX, Book
from base import HOURS, OUT, SRC, START_CASH, read, save
from controls import decisions
from increment import choices
from later import scheduled

RATE = 0.0008


def trace(
    b, oid, h, before, risk, observations=None, track=False, *, take=None, share=0.001
):
    """risk from decision minute 0. Optional independent trades replace candles."""
    i = b.index[oid]
    assert i >= 0
    fields = b.inputs[i]
    side, ref, step, minimum, terminal, last = fields[:6]
    if fields[7]:
        minimum = 25.0
    if not fields[8]:
        return None, [], []
    entry_set = b.quotes[b.offsets[i] : b.offsets[i + 1]]
    ptr = i + (HOURS.index(h) + 1) * b.n
    exit_set = b.quotes[b.offsets[ptr] : b.offsets[ptr + 1]]

    def quote(m):
        if observations is not None:
            return observations.get(m, (0.0, 0.0))
        x = entry_set[m] if m < 2 else exit_set[m - 60 * h]
        return x[1], x[2]

    def cap(m):
        return math.floor(share * quote(m)[1] / step + 1.0e-10)

    plan = math.floor(before * 0.6 / ref / step + 1.0e-10)
    order = min(plan, cap(0))
    if order * step * ref < minimum:
        return None, [], []
    if take is None:
        lots, entry = min(order, cap(1)), quote(1)[0]
    else:
        lots, entry = take(oid, 0, order, step)
    if lots <= 0:
        return None, [], []
    size = lots * step
    target = h * 60 + 1
    m = target
    remaining = lots
    penalty = 0.0
    exits = []
    if terminal <= target:
        end = int(terminal)
        exits = [(end, lots, last)]
        penalty = last * size * 0.05
    else:
        while remaining:
            if m >= terminal:
                exits.append((int(terminal), remaining, last))
                penalty = last * remaining * step * 0.05
                break
            if m >= len(risk) or (observations is not None and m >= target + 59):
                raise ValueError("unclosed independent trace", oid, h, m)
            if take is not None and m == target:
                n, px = take(oid, h, min(remaining, cap(m - 1)), step)
            else:
                n, px = min(remaining, cap(m - 1), cap(m)), quote(m)[0]
            if n > 0:
                exits.append((m, n, px))
                remaining -= n
            m += 1
        end = exits[-1][0]
    cash0 = before - size * entry * RATE
    changes = np.zeros(end + 1)
    reduced = np.zeros(end + 1, dtype="i8")
    sales = 0.0
    for when, count, px in exits:
        q = count * step
        changes[when] = side * q * (px - entry) - q * px * RATE
        reduced[when] = count
        sales += q * px
    changes[end] -= penalty
    qafter = (lots - reduced.cumsum()) * step
    qbefore = np.r_[size, qafter[:-1]]
    assert qafter[-1] == 0
    flow = np.zeros(end + 1)
    events = []
    for j in range(60, end + 1, 60):
        f = b.fund[b.hours[i] + j // 60]
        if f[5]:
            flow[j] = -side * qbefore[j] * f[0] * f[2]
            if track:
                events.append(
                    dict(
                        minute=j,
                        qty=qbefore[j],
                        rate=f[0],
                        offset_ms=f[1],
                        mark=f[2],
                        proxy=f[3],
                        payment=flow[j],
                    )
                )
    balance = cash0 + np.cumsum(changes + flow)
    left = np.r_[cash0, balance[:-1]]
    # On a settlement minute consider both sides of the actual rate event
    # for the adverse envelope. Minute-close sample follows any exit fills.
    stop = end if penalty else end + 1
    sel = slice(1, stop)
    a = risk[sel]
    assert len(a) > 0 and (a > 0).all() and np.isfinite(a).all()
    q = qbefore[sel]
    post = left[sel] + flow[sel]
    lo, hi, c = a.T
    low_price = lo if side > 0 else hi
    high_price = hi if side > 0 else lo
    low = np.minimum(post, left[sel]) + q * (
        side * (low_price - entry) - RATE * low_price
    )
    high = np.maximum(post, left[sel]) + q * (
        side * (high_price - entry) - RATE * high_price
    )
    m1 = qafter[sel]
    close = balance[sel] + m1 * (side * (c - entry) - RATE * c)
    ratio = np.minimum(
        low / (q * low_price),
        (
            np.minimum(post, left[sel])
            + q * (side * (high_price - entry) - RATE * high_price)
        )
        / (q * high_price),
    )
    after = balance[-1]
    obs = np.r_[before, close, after]
    trough = np.r_[before, np.minimum(close, low), after]
    peak = np.r_[before, np.maximum(close, high), after]
    upper = 1.0 - trough / np.maximum.accumulate(peak)
    lower = 1.0 - obs / np.maximum.accumulate(obs)
    fields = dict(
        oid=oid,
        qty=size,
        entry=entry,
        exit=sales / size,
        end_min=end,
        net=after - before,
        after=after,
        funding=flow.sum(),
        gross=side * (sales - size * entry),
        penalty=penalty,
        equity_min=trough.min(),
        low=trough.min(),
        high=peak.max(),
        inside=upper.max(),
        close_low=obs.min(),
        close_high=obs.max(),
        inside_close=lower.max(),
        margin=ratio.min(),
        risk_minute=int(ratio.argmin() + 1),
        mark_worst=low_price[int(ratio.argmin())],
        high_mark=hi.max(),
        low_mark=lo.min(),
    )
    return fields, exits, events


def verify_day(v, obs):
    if obs is None:
        assert v[IDX["status"]] != 0
        return 0.0
    errors = []
    for key in [
        "qty",
        "entry",
        "exit",
        "end_min",
        "net",
        "funding",
        "gross",
        "penalty",
        "after",
    ]:
        want = v[IDX[key]]
        if key in ["net", "after"]:
            want += v[IDX["unfunded"]]
        errors.append(abs(want - obs[key]))
    assert max(errors) < 1.0e-6, (obs, errors)
    return max(errors)


def mark_checks():
    b = Book()
    group = choices(b, read("risk_day", SRC))
    p = b.picks[["B36", "U36"]].copy()
    p["U36_range"] = group["U36_range"]
    ref = Book(override=(b.x, b.feat, p, SRC / "tape_market.npz"))
    with np.load(SRC / "minute_mark.npz") as data:
        assert np.array_equal(data["oid"], ref.oid)
        vals = np.cumsum(data["changes"], axis=0) / 1.0e8
        pos = data["offsets"]
    marks = {}
    checks = []
    for i, oid in enumerate(ref.oid):
        n = (ref.hours[i + 1] - ref.hours[i]) * 60
        a = vals[pos[i + 1] - n : pos[i + 1]]
        marks[oid] = a
        low = a[:, 0].reshape(-1, 5).min(1)
        high = a[:, 1].reshape(-1, 5).max(1)
        paired = np.column_stack([low, high])
        orig = ref.marks[ref.hours[i] * 12 : ref.hours[i + 1] * 12]
        err = np.abs(paired / orig - 1)
        checks.append(
            dict(
                oid=oid,
                windows=len(paired),
                changed=(np.abs(paired - orig) > 1.0e-8).any(1).sum(),
                max_bp=err.max() * 1.0e4,
            )
        )
    save(pd.DataFrame(checks), OUT / "minute_alignment.csv.gz")
    records = []
    risk = []
    for name in p.columns:
        ids = ref.effective[name]
        for h in HOURS:
            v = ref.path(ids, h)
            rows = []
            for oid, row in zip(ids, v):
                obs, _, _ = trace(ref, oid, h, row[IDX["before"]], marks[oid])
                error = verify_day(row, obs)
                if obs is not None:
                    rows.append(dict(rule=name, hours=h, error=error, **obs))
            z = pd.DataFrame(rows)
            out = dict(
                rule=name,
                hours=h,
                n=len(z),
                error=z.error.max(),
                min_equity=z.equity_min.min(),
                margin=z.margin.min(),
                margin_oid=int(z.oid.loc[z.margin.idxmin()]),
                original_dd=ref.risk(ids, v)[0].max(),
            )
            for key, pre in [("m1", ""), ("close", "close_")]:
                peak = np.maximum.accumulate(
                    np.r_[START_CASH, z[pre + "high"].to_numpy()]
                )[:-1]
                inside = z["inside" if not pre else "inside_close"].to_numpy()
                dd = np.maximum(1 - z[pre + "low"].to_numpy() / peak, inside)
                out[key + "_dd"] = dd.max()
                out[key + "_oid"] = int(z.oid.iloc[dd.argmax()])
            risk.append(out)
            records.extend(rows)
    save(pd.DataFrame(risk), OUT / "minute_risk.csv")
    save(pd.DataFrame(records), OUT / "minute_detail.csv.gz")


def extremes():
    x = read("tail_windows", SRC)
    marks = read("tail_marks", SRC)
    z = read("later_opens", SRC)
    feat, p = scheduled(z)
    late = Book(override=(z, feat, p, SRC / "later.npz"))
    early_x = read("wd06", SRC)
    feat2, p2 = decisions(early_x)
    ctl = Book(override=(early_x, feat2, p2, SRC / "wd06.npz"))
    main = Book()
    results = []
    orders = []
    charges = []
    for (date, sym), g in x.groupby(["date", "symbol"]):
        raw = marks[(marks.date == date) & (marks.symbol == sym)].sort_values("minute")
        for label, b in [("main", late if date >= "2026-12-01" else main)] + (
            [("06", ctl)] if date == "2022-05-12" else []
        ):
            valid = (b.x.date == date) & (b.x.symbol == sym)
            oid = b.x.loc[valid, "oid"].item()
            t = int(b.x.t.loc[oid])
            risk = raw[["low", "high", "close"]].to_numpy()[t:]
            for rule in ["B36", "U36", "C36"]:
                if rule not in b.effective:
                    continue
                ids = b.effective[rule]
                j = np.searchsorted(ids, oid)
                if j >= len(ids) or ids[j] != oid:
                    continue
                for h in HOURS:
                    path = b.path(ids, h)
                    v = path[j]
                    if v[IDX["status"]] != 0:
                        continue
                    before = v[IDX["before"]]
                    tag = dict(
                        date=date,
                        symbol=sym,
                        clock=label,
                        rule=rule,
                        hours=h,
                        oid=oid,
                        before=before,
                    )
                    obs, exits, fees = trace(b, oid, h, before, risk, track=True)
                    err = verify_day(v, obs)
                    row = dict(
                        **tag,
                        side=b.inputs[b.index[oid], 0],
                        capital_after=v[IDX["after"]],
                        account_net=v[IDX["net"]],
                        stopped=int(v[IDX["bankrupt"]]),
                        error=err,
                    )
                    row.update(obs)
                    row["shadow_net"] = row.pop("net")
                    row["shadow_after"] = row.pop("after")
                    row["ret"] = b.x.ret.loc[oid]
                    for minute, lots, px in exits:
                        orders.append(dict(**tag, minute=minute, lots=lots, px=px))
                    for f in fees:
                        charges.append(dict(**tag, **f))
                    for kind in ["trades", "aggTrades"]:
                        price = {}
                        closes = {}
                        for _, o in g.iterrows():
                            vol = o[kind + "_v"]
                            if vol > 0:
                                price[int(o.minute) - t] = (o[kind + "_q"] / vol, vol)
                                closes[int(o.minute) - t] = o[kind + "_c"]
                        ret = closes[-1] / closes[-31] - 1
                        obj, _, _ = trace(b, oid, h, before, risk, observations=price)
                        row[kind + "_ret"] = ret
                        for field in ["net", "entry", "exit", "funding", "qty"]:
                            row[kind + "_" + field] = obj[field] if obj else np.nan
                    results.append(row)
    save(pd.DataFrame(results), OUT / "tails.csv")
    save(pd.DataFrame(orders), OUT / "tail_exits.csv")
    save(pd.DataFrame(charges), OUT / "tail_funding.csv")


if __name__ == "__main__":
    mark_checks()
    extremes()
