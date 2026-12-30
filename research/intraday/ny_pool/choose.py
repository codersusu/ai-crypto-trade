"""Rules frozen in PLAN.md. Decision output is one row id per weekday, -1 for cash.
No future prices, exit information or fitted coefficients enter the ranking.
"""

import argparse

import numpy as np
import pandas as pd

from base import HERE, OUT, SRC, TRADE_DAYS, N, opens, read, save

RULES = "BTC ETH B2 B6 B12 B36 C6 C12 C36 U36 R36 ALT KEEP WIDE FLOW CARRY VOTE MIX EVENT QUIET".split()


def measures(x):
    v = x.loc[x.bars.eq(35), ["symbol", "amount", "oid", "ret"]].copy()
    v["amp"] = v.ret.abs()
    v["slot"] = v.oid // N
    g = v.groupby("symbol", sort=False, observed=True)
    age = v.slot - g.slot.shift(20)
    keep = age.le(40)

    def lag(s):
        return s.shift().rolling(20, min_periods=20).median()

    m = g[["amp", "amount"]].transform(lag).where(keep, axis=0).reindex(x.index)
    scale = m.amp.where(m.amp > 0)
    side = np.sign(x.ret).fillna(0).astype(int)
    votes = side.to_numpy().reshape(-1, N)
    wide = np.where(
        votes > 0,
        (votes > 0).sum(1)[:, None],
        np.where(votes < 0, (votes < 0).sum(1)[:, None], 0),
    ).ravel()
    f = (x.flow * side > 0) & (x.amount >= m.amount)
    c = (x.prev_rate * side <= 0) & (side != 0)
    count = (wide >= 24).astype(int) + f.astype(int) + c.astype(int)
    return pd.DataFrame(
        dict(
            oid=x.oid,
            scale=scale,
            rel_vol=x.amount / m.amount,
            multiple=x.ret.abs() / scale,
            wide=wide,
            flow_ok=f,
            carry_ok=c,
            votes=count,
        )
    )


def decide(x, feat):
    assert x.index.equals(pd.RangeIndex(len(x))) and len(x) % N == 0
    day = np.arange(len(x) // N)

    def ar(v):
        return v.to_numpy().reshape(-1, N)

    ret = ar(x.ret.abs())
    both = np.isfinite(ret[:, :2]).all(1)
    mult = ar(feat.multiple)

    def pick(width, standard=False, common=False, lo=0):
        val = mult if standard else ret
        ok = (ret >= 0.006) & np.isfinite(val)
        if common:
            ok &= np.isfinite(mult)
        z = np.where(ok, val, -np.inf)[:, lo:width]
        j = lo + z.argmax(1)
        return np.where(ok[day, j], day * N + j, -1)

    def gate(idx, mask):
        return np.where((idx >= 0) & mask.to_numpy()[np.maximum(idx, 0)], idx, -1)

    b = np.where(both, pick(2), -1)
    rules = {"BTC": pick(1), "ETH": pick(2, lo=1), "B2": b}
    for size in (6, 12, 36):
        rules[f"B{size}"] = pick(size)
        rules[f"C{size}"] = pick(size, True)
    rules["U36"] = pick(36, common=True)
    rules["R36"] = gate(rules["C36"], feat.multiple >= 3)
    alt = gate(pick(36, True, lo=2), feat.multiple >= 3)
    rules["ALT"] = np.where((b < 0) & both, alt, -1)
    rules["KEEP"] = np.where(b >= 0, b, rules["ALT"])
    rules["WIDE"] = gate(b, feat.wide >= 24)
    rules["FLOW"] = gate(b, feat.flow_ok)
    rules["CARRY"] = gate(b, feat.carry_ok)
    rules["VOTE"] = gate(b, feat.votes >= 2)
    rules["MIX"] = gate(rules["KEEP"], feat.votes >= 2)
    rules["EVENT"] = gate(b, x.event != "none")
    rules["QUIET"] = gate(b, x.event == "none")
    return pd.DataFrame(rules)[RULES]


def independent(x):
    return x.loc[x.ret.abs() >= 0.006, "oid"].to_numpy()


def months(x, p):
    rows = []
    for rule in ["B2", "B36", "C36", "ALT"]:
        hits = x.loc[
            p.loc[p[rule] >= 0, rule], ["oid", "symbol", "date", "day", "ret", "t"]
        ].copy()
        h = hits[~hits.date.str[:7].duplicated()]
        rows.append(h.assign(rule=rule))
    return pd.concat(rows, ignore_index=True)


def main(export=False):
    x = opens()
    feat = measures(x)
    p = decide(x, feat)
    save(feat, OUT / "observables.csv.gz")
    save(
        p.assign(date=TRADE_DAYS.strftime("%Y-%m-%d"))[["date", *RULES]],
        OUT / "decisions.csv.gz",
    )
    m = months(x, p)
    if export:
        save(m, SRC / "sample.csv")
    else:
        pd.testing.assert_frame_equal(m, read("sample", SRC), check_exact=True)
    print(
        (p >= 0).sum().to_dict(),
        "qualified",
        len(independent(x)),
        "sample",
        len(m),
        m.oid.nunique(),
    )
    if not export:
        a = read("baseline", SRC)
        a = a[(a.period == "all") & (a.hours == 8)]
        z = x.loc[p.loc[p.B2 >= 0, "B2"]]
        for field in ("date", "symbol"):
            assert np.array_equal(a[field], z[field])
        print("B2 matched pinned trades", len(z))
        return
    old = (
        pd.read_csv(
            HERE.parent / "ny_audit" / "tables" / "calendar.csv.gz",
            usecols=["date", "asset", "r", "signal"],
            parse_dates=["date"],
        )
        .set_index("date")
        .loc[TRADE_DAYS]
    )
    assert (old.signal.to_numpy() == (p.B2 >= 0)).all()
    z = x.loc[p.loc[p.B2 >= 0, "B2"]]
    assert (old[old.signal].asset.to_numpy() == z.symbol.to_numpy()).all()
    assert np.allclose(old[old.signal].r, z.ret, rtol=0, atol=1.0e-12)
    print("B2 matched", len(z))
    ii = TRADE_DAYS.year >= 2023
    for k in ("B6", "B12", "B36", "C36", "ALT", "KEEP", "VOTE", "MIX"):
        print(
            k,
            "since 23",
            sum((p[k] >= 0) & ii),
            sum((p[k] == p.B2) & (p.B2 >= 0) & ii),
            "core retained",
        )
    print(
        "step unavailable on qualifying days",
        x.loc[
            (x.ret.abs() >= 0.006) & x.step.isna(), ["symbol", "date", "ret"]
        ].to_dict("records"),
    )


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--export", action="store_true")
    main(args.parse_args().export)
