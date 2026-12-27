"""Offline long-option replay using retained public trade rows. No order APIs."""

from pathlib import Path
import math, json
import pandas as pd, numpy as np
from collections import defaultdict
from collect import assets, days, name, ts
from datetime import timedelta

ROOT = Path(__file__).resolve().parent
DAY = timedelta(days=1)
SPEC = {
    "standard": (0.10, 0.10, 9, 1.0),
    "budget5": (0.05, 0.10, 9, 1.0),
    "budget20": (0.20, 0.10, 9, 1.0),
    "part1": (0.10, 0.01, 9, 1.0),
    "part50": (0.10, 0.5, 9, 1.0),
    "delay": (0.10, 0.1, 10, 1.0),
    "slip2": (0.10, 0.10, 9, 2.0),
}
RULES = {
    "straddle": "CP",
    "cheap": "CP",
    "realized": "CP",
    "iv_jump": "CP",
    "put": "P",
    "put_down": "P",
    "call": "C",
}


def norm(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def estimate(S, K, iv):
    v = iv * math.sqrt(7 / 365)
    d = math.log(S / K) / v + 0.5 * v
    call = S * norm(d) - K * norm(d - v)
    return dict(C=call, P=call + K - S)


def snap(x, unit):
    return math.floor(x / unit + 1e-10) * unit


def load():
    a = pd.read_csv(ROOT / "indices.csv", parse_dates=["day"])
    a.day = a.day.dt.date
    m = pd.read_csv(ROOT / "metadata.csv")
    b = pd.read_csv(ROOT / "trades.csv", dtype={"trade_id": str})
    assert not a.duplicated(["asset", "day"]).any() and not m.instrument_name.duplicated().any()
    assert not b.duplicated(["trade_id", "instrument_name"]).any()
    assert (b.price > 0).all() and (b.index_price > 0).all()
    assert len(m) == 412 and (m.contract_size == 1).all()
    assert b.instrument_name.isin(m.instrument_name).all()
    rows = b[(b.direction == "buy") & b.combo_id.isna() & b.block_trade_id.isna()]
    books = {}
    for sym, z in rows.groupby("instrument_name"):
        books[sym] = list(z.sort_values(["timestamp", "trade_id"]).itertuples())
    meta = {r.instrument_name: r for r in m.itertuples()}
    for sym, r in meta.items():
        assert abs(r.taker_commission - 0.0003) < 1e-10
    calendar = []
    for coin in assets:
        c = a[a.asset == coin].set_index("day").sort_index()
        dd = c.delivery
        assert list(c.index) == [c.index[0] + i * DAY for i in range(len(c))]
        rv = np.log(dd).diff().rolling(21).std() * math.sqrt(365)
        prior = c.dvol_close.shift().rolling(90).median()
        step = {"BTC": 1000, "ETH": 100}[coin]
        for d in days:
            exp = d + 7 * DAY
            S = dd[d]
            K = round(S / step) * step
            iv = c.dvol_close[d - DAY]
            med = prior[d - DAY]
            jump = iv - c.dvol_close[d - 8 * DAY]
            x = dict(
                coin=coin,
                date=d,
                expiry=exp,
                spot=S,
                strike=K,
                settle=dd[exp],
                dvol=iv,
                median=med,
                rv=rv[d] * 100,
                jump=jump,
                ret21=dd[d] / dd[d - 21 * DAY] - 1,
            )
            assert all(math.isfinite(x[k]) for k in ["dvol", "median", "rv", "jump", "ret21"])
            x["gates"] = dict(
                straddle=True,
                cheap=iv < med,
                realized=rv[d] * 100 > iv,
                iv_jump=jump > 10,
                put=True,
                put_down=x["ret21"] < 0,
                call=True,
            )
            x["theo"] = estimate(S, K, iv / 100)
            x["tickers"] = {side: name(coin, exp, K, side) for side in "CP"}
            for sym in x["tickers"].values():
                if sym in meta:
                    info = meta[sym]
                    assert (
                        info.strike == K
                        and info.settlement_currency == coin
                        and info.expiration_timestamp == ts(exp, 8)
                    )
                for t in books.get(sym, []):
                    assert ts(d, 9) <= t.timestamp < ts(d, 12)
            calendar.append(x)
    return calendar, meta, books


def tick(info, price):
    size = info.tick_size
    for level in json.loads(info.tick_steps):
        if price > level["above_price"]:
            size = level["tick_size"]
    return size


def run(chain, meta, books, rule, capital, case):
    budget, part, hour, mult = SPEC[case]
    coin = chain[0]["coin"]
    sides = RULES[rule]
    nav = capital
    paths = []
    tape = []
    tags = dict(coin=coin, rule=rule, capital=capital, case=case)
    for x in chain:
        amt = nav * budget
        spent = pay = entryfee = deliveryfee = fx = slipUSD = 0.0
        dt = x["date"]
        K = x["strike"]
        S = x["spot"]
        D = x["settle"]
        g = x["gates"][rule]
        rec = {k: v for k, v in x.items() if k not in ["gates", "theo", "tickers", "coin"]}
        syms = {x["tickers"][s]: s for s in sides}
        valid = all(sym in meta and meta[sym].creation_timestamp <= ts(dt, hour) for sym in syms)
        q = {"P": 0.0, "C": 0.0}
        target = 0.0
        trade_count = 0
        min_plan = np.nan
        if valid:
            units = {meta[sym].min_trade_amount for sym in syms}
            assert len(units) == 1
            lot = units.pop()
            min_plan = lot * sum(1.3 * x["theo"][s] + S * 0.0003 for s in sides) * 1.002
        if valid and g:
            target = lot * math.floor(amt / min_plan + 1e-10)
            trades = sorted(
                [t for sym in syms for t in books.get(sym, []) if t.timestamp >= ts(dt, hour)],
                key=lambda t: (t.timestamp, t.trade_id),
            )
            for t in trades:
                side = syms[t.instrument_name]
                cap = min(target - q[side], t.amount * part)
                if cap < lot - 1e-10:
                    continue
                info = meta[t.instrument_name]
                # Observed buyer price plus a reserve of >= 1 tick and >= 2%, rounded up to ticks.
                step = tick(info, t.price)
                p = t.price + math.ceil(mult * max(0.02 * t.price, step) / step - 1e-10) * step
                step = tick(info, p)
                p = math.ceil(p / step - 1e-10) * step
                fee = min(0.00030, 0.125 * p)
                price = (p + fee) * t.index_price * 1.002
                qty = snap(min(cap, (amt - spent) / price), lot)
                if qty <= 0:
                    continue
                cost = qty * price
                spent += cost
                q[side] += qty
                trade_count += 1
                entryfee += qty * t.index_price * fee
                fx += cost - cost / 1.002
                slipUSD += qty * t.index_price * (p - t.price)
                if case == "standard":
                    tape.append(
                        dict(
                            **tags,
                            date=dt,
                            symbol=t.instrument_name,
                            ts=t.timestamp,
                            trade_id=t.trade_id,
                            quantity=qty,
                            price=p,
                            cost=cost,
                        )
                    )
        for side in sides:
            v = max(0.0, (D - K) if side == "C" else (K - D))
            df = min(0.00015 * D, 0.125 * v)
            deliveryfee += q[side] * df
            fx += q[side] * (v - df) * 0.002
            pay += q[side] * (v - df) * 0.998
            assert -1e-9 <= q[side] <= target + 1.0e-9
        assert spent <= amt + 1.0e-7 and nav - spent >= 0
        both = min(q.values()) > 0
        unbalanced = len(sides) == 2 and abs(q["C"] - q["P"]) > 1e-9
        paths.append(
            dict(
                **tags,
                **rec,
                signal=g,
                valid=valid,
                min_plan=min_plan,
                target=target,
                call_q=q["C"],
                put_q=q["P"],
                both=both,
                unbalanced=unbalanced,
                fills=trade_count,
                capital_before=nav,
                paid=spent,
                credit=pay,
                entry_fee=entryfee,
                delivery_fee=deliveryfee,
                fx=fx,
                slip=slipUSD,
                nav=nav - spent + pay,
            )
        )
        nav = nav - spent + pay
    df = pd.DataFrame(paths)
    high = np.maximum.accumulate(np.r_[capital, df.nav])
    hit = df.paid > 0
    assert (df.nav > 0).all() and np.isclose(capital + df.credit.sum() - df.paid.sum(), nav)
    n = (chain[-1]["expiry"] - chain[0]["date"]).days
    assert n == 721
    cut = df[df.expiry.map(lambda t: t.year) == 2025].nav.iloc[-1]
    result = dict(
        **tags,
        weeks=len(df),
        signals=int(df.signal.sum()),
        not_listed=int((df.signal & ~df.valid).sum()),
        too_small=int((df.signal & df.valid & df.target.eq(0.0)).sum()),
        no_fill=int((~hit & df.target.gt(0.0)).sum()),
        active=int(hit.sum()),
        both=int(df.both.sum()),
        unequal=int(df.unbalanced.sum()),
        fills=int(df.fills.sum()),
        wins=int((df.credit > df.paid).sum()),
        final=nav,
        cagr=(nav / capital) ** (365 / n) - 1,
        ret2025=cut / capital - 1,
        ret2026=nav / cut - 1,
        dd=(1 - df.nav / high[1:]).max(),
        stress=(1 - (df.capital_before - df.paid) / high[:-1]).max(),
        worst=((df.credit - df.paid) / df.capital_before).min(),
        paid=df.paid.sum(),
        credit=df.credit.sum(),
        fee=df.entry_fee.sum() + df.delivery_fee.sum(),
        fx=df.fx.sum(),
        slip=df.slip.sum(),
    )
    assert (
        result["active"] + result["not_listed"] + result["too_small"] + result["no_fill"]
        == result["signals"]
    )
    return result, paths if case == "standard" else [], tape


def main():
    calendar, meta, books = load()
    allrows = []
    allpaths = []
    alltape = []
    for coin in assets:
        chain = [x for x in calendar if x["coin"] == coin]
        for rule in RULES:
            for capital in (100, 1000, 10000):
                for case in SPEC:
                    r, p, t = run(chain, meta, books, rule, capital, case)
                    allrows.append(r)
                    allpaths += p
                    alltape += t

    def save(z, fn):
        pd.DataFrame(z).to_csv(
            ROOT / fn,
            index=False,
            compression={"method": "gzip", "mtime": 0} if fn.endswith(".gz") else None,
        )

    save(allrows, "summary.csv")
    save(allpaths, "weeks.csv.gz")
    save(alltape, "orders.csv.gz")
    print(
        pd.DataFrame(allrows)
        .query("case=='standard' and (capital==10000 or rule=='straddle')")[
            [
                "coin",
                "rule",
                "capital",
                "signals",
                "not_listed",
                "too_small",
                "no_fill",
                "active",
                "both",
                "unequal",
                "cagr",
                "dd",
                "stress",
                "ret2025",
                "ret2026",
                "paid",
                "credit",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
