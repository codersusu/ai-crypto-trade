"""Reprice fixed decisions with subsequent same-aggressor public executions.

No claim of a passive fill or historical queue priority. A parent order has
one lot size. Sub-lot participation is accumulated over a chronological prefix.
Price is the volume weighted cost of that prefix, not the price at the end.
"""

from dataclasses import replace
import io
import argparse
import hashlib
import json
import zipfile
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.csv as pac
from common import MAJORS, CACHE, csv, ms, get, cache_bytes, digest
from prints import paths, unpack, LIMIT, PARSER
from sim import Market, when, CASES, run, stats
from tape_price import Participation
from performance import CORE, RAW, decisions, mainperiod
from baselines import orders
from opportunities import within
from vision import COLUMNS


def each_window(d, meta, bars, m):
    asset = d.asset
    start = (when(d.t) - ms(d.date)) // 60000
    a = m.bars[asset]
    assert bars.shape == (1440, len(COLUMNS))
    for label, left, right in [
        ("signal", -35, 0),
        ("entry", 1, 2),
        ("four", 1, 241),
        ("eight", 1, 481),
        ("full", 0 - start, 1440 - start),
    ]:
        region = slice(start + left, start + right)
        observed = bars[region]
        expected = np.column_stack([a[c][d.t + left : d.t + right] for c in COLUMNS])
        ok = observed[:, 4] > 0
        diff = ~np.isclose(observed, expected, rtol=1e-8, atol=1e-7, equal_nan=True)
        amount = observed[:, 5].sum()
        yield dict(
            date=d.date,
            asset=asset,
            window=label,
            minutes=right - left,
            zero=(~ok).sum(),
            empty_k=(expected[:, 4] <= 0).sum(),
            changed=(diff.any(1) & ok).sum(),
            prices=(diff[:, :4].any(1) & ok).sum(),
            count=(diff[:, 6] & ok).sum(),
            volume=(diff[:, [4, 5, 7, 8]].any(1) & ok).sum(),
            amount=amount,
            amount_k=expected[:, 5].sum(),
            flow=observed[:, 8].sum() * 2 / amount - 1 if amount > 0 else np.nan,
            flow_k=expected[:, 8].sum() * 2 / expected[:, 5].sum() - 1
            if expected[:, 5].sum() > 0
            else np.nan,
            reference_return=expected[-1, 3] / expected[4, 3] - 1
            if label == "signal"
            else np.nan,
            observed_return=observed[-1, 3] / observed[4, 3] - 1
            if label == "signal" and ok.all()
            else np.nan,
            id_gaps=meta["jumps"],
        )


def supplement(meta, minute):
    """Retry a *real* next-minute window including 2s of boundary headroom."""
    src = meta["url"]
    start = when(minute)
    assert ms(meta["date"]) <= start <= ms(meta["date"]) + 86400000 - 62000
    p = CACHE / "prints" / ("more_" + meta["asset"] + "_" + str(minute) + ".npz")
    if not p.exists():
        print("extra", meta["date"], meta["asset"], minute, flush=True)
        body = get(src, timeout=140)
        assert hashlib.sha256(body).hexdigest() == meta["sha256"]
        take = []
        types = [
            pa.int64(),
            pa.float64(),
            pa.float64(),
            pa.float64(),
            pa.int64(),
            pa.bool_(),
        ]
        cols = "id price qty quote_qty time is_buyer_maker".split()
        with zipfile.ZipFile(io.BytesIO(body)) as z:
            with z.open(z.namelist()[0]) as data:
                a = data.readline()
                has = a.lower().startswith(b"id,")
            with z.open(z.namelist()[0]) as data:
                if has:
                    data.readline()
                for batch in pac.open_csv(
                    data,
                    read_options=pac.ReadOptions(
                        column_names=cols, use_threads=False, block_size=1 << 22
                    ),
                    convert_options=pac.ConvertOptions(
                        column_types=dict(zip(cols, types, strict=True)),
                        true_values=["true", "True", "TRUE"],
                        false_values=["false", "False", "FALSE"],
                    ),
                ):
                    t = batch.column(4).to_numpy()
                    if not len(t):
                        continue
                    ix = (t >= start) & (t < start + 62000)
                    if ix.any():
                        frame = batch.to_pandas()
                        take.append(frame[ix])
        dd = pd.concat(take, ignore_index=True) if take else pd.DataFrame(columns=cols)
        assert dd.id.is_unique
        dd = dd.sort_values(["time", "id"])
        buf = io.BytesIO()
        np.savez_compressed(
            buf,
            t=dd.time.to_numpy(dtype="i8"),
            p=dd.price.to_numpy(dtype=float),
            q=dd.qty.to_numpy(dtype=float) * np.where(dd.is_buyer_maker, -1, 1),
        )
        cache_bytes(p, buf.getvalue())
    with np.load(p) as values:
        return values["t"], values["p"], values["q"]


class TradeMarket(Participation, Market):
    def __init__(self, x):
        super().__init__("gaps")
        self.reset()
        self.bytime = {s: {} for s in MAJORS}
        self.byday = {}
        self.diagnostic = []
        self.full_usd = {}
        self.anomalies = []
        for d in x.itertuples():
            j, p = paths(d)
            meta = json.loads(j.read_bytes())
            assert meta["parsed"] == digest(p) and meta["parser"] == PARSER
            assert meta["t"] == d.t and meta["side"] == d.side
            assert meta["invalid"] == 0 and meta["backward"] == 0
            self.byday[d.asset, d.date] = meta
            tick, bars = unpack(p)
            self.diagnostic.extend(each_window(d, meta, bars, self))
            ts = when(d.t) + tick["offset"].astype("i8")
            assert np.all(np.diff(ts) >= 0)
            for win in meta["windows"]:
                k = int(win["minute"]) + d.t
                side = int(win["sign"])
                self.bytime[d.asset][k] = (ts, tick["price"], tick["qty"])
                self.full_size[d.asset, k, side, 500] = win["qty500"]
                for lag in (0, 500, 2000):
                    self.full_usd[d.asset, k, side, lag] = win[f"usd{lag}"]

    def request(self, s, i, side):
        if i not in self.bytime[s]:
            date = pd.Timestamp(when(i), unit="ms", tz="UTC").strftime("%Y-%m-%d")
            self.bytime[s][i] = supplement(self.byday[s, date], i)
        key = s, i, side, self.lag
        first = key not in self.request_cache
        result = super().request(s, i, side)
        if first and key in self.full_usd:
            value = result[3][-1] if len(result[3]) else 0
            full = self.full_usd[key]
            if full <= LIMIT:
                assert abs(value - full) <= 1e-6 * max(1.0, full)
            else:
                assert value >= LIMIT - 1e-6
        return result

    def quote(self, asset, minute, side, requested, step, case):
        units, px, vol, stamp = super().quote(
            asset, minute, side, requested, step, case
        )
        key = asset, minute, side, self.lag
        if key in self.full_usd and units < requested:
            assert self.full_usd[key] < LIMIT, ("cannot infer fill", key)
        if units:
            assert (
                stamp >= when(minute) + self.lag
                and stamp < when(minute) + self.lag + 60000
            )
        return units, px, vol, stamp


def relative(events, m):
    a = events[events.action.isin(["open", "close"])].copy()
    a["minute"] = (a.time_ms.values - when(0) - m.lag) // 60000
    b = np.array([m.bars[row.asset]["o"][row.minute] for row in a.itertuples()])
    a["reference_open"] = b
    a["adverse_bp"] = a.side * (a.px / b - 1) * 10000
    a["fill_ms"] = a.time_ms - (when(0) + a.minute * 60000 + m.lag)
    return a


def analyze(m, x):
    records = []
    books = []
    flows = []
    comparisons = []
    for rule in CORE:
        periods = ["all", "early"] if rule in RAW else []
        periods += ["test", "test_early", "late", "dec"]
        for span in periods:
            d = x[within(x, span)]
            plans = orders(d, rule)
            if not plans:
                continue
            large = span == mainperiod(rule) or span == "test"
            configs = [("base", 500, 5, 3, 0.01)]
            if large:
                configs.extend(
                    [
                        (key, 500, c.fee, c.friction, 0.01)
                        for key, c in CASES.items()
                        if key != "base"
                    ]
                )
                configs.extend(
                    [
                        ("base", 0, 5, 3, 0.01),
                        ("base", 2000, 5, 3, 0.01),
                        ("base", 500, 5, 3, 0.005),
                        ("base", 500, 5, 0, 0.01),
                        ("base", 500, 5, 1, 0.01),
                    ]
                )
            for case, lag, fee, impact, participation in configs:
                m.lag = lag
                m.fraction = participation
                c = replace(CASES[case], capacity="tape", fee=fee, friction=impact)
                primary = (
                    lag == 500
                    and fee == 5
                    and impact == 3
                    and participation == 0.01
                    and case == "base"
                )
                data, events = run(m, plans, c, risk=True, details=True)
                price = relative(events, m)
                info = stats(data, span)
                if span == "dec":
                    info.pop("cagr", None)
                tag = dict(
                    rule=rule,
                    period=span,
                    case=case,
                    lag=lag,
                    fee=fee,
                    impact=impact,
                    participation=participation,
                )
                records.append(
                    dict(
                        **tag,
                        **info,
                        price_p50=price.adverse_bp.median(),
                        price_p95=price.adverse_bp.quantile(0.95),
                        price_avg=price.adverse_bp.mean(),
                        fill_p50=price.fill_ms.median(),
                        fill_p95=price.fill_ms.quantile(0.95),
                        fill_max=price.fill_ms.max(),
                    )
                )
                if primary and span in (mainperiod(rule), "dec"):
                    # Keep the rate (bp) distinct from each fill's charge (USDT).
                    detail = tag.copy()
                    detail["fee_bp"] = detail.pop("fee")
                    assert not set(detail) & (set(events) | set(data) | set(price))
                    assert abs(events.fee.sum() - data.commission.sum()) < 1e-6
                    assert abs(price.fee.sum() - data.commission.sum()) < 1e-6
                    books.append(data.assign(**detail))
                    flows.append(events.assign(**detail))
                    comparisons.append(price.assign(**detail))
        print(rule, len(m.request_cache), flush=True)
    csv(pd.DataFrame(records), "ticks_performance.csv")
    csv(pd.concat(books), "ticks_trades.csv.gz")
    csv(pd.concat(flows), "ticks_events.csv.gz")
    csv(pd.concat(comparisons), "ticks_vs_open.csv.gz")


def main():
    args = argparse.ArgumentParser()
    args.add_argument("--partial", action="store_true")
    part = args.parse_args().partial
    x = decisions()
    if part:
        x = x[[paths(r)[0].exists() for r in x.itertuples()]]
    m = TradeMarket(x)
    audit = pd.DataFrame(m.diagnostic)
    print(
        audit.groupby("window")[
            ["minutes", "zero", "empty_k", "changed", "prices", "count", "volume"]
        ].sum(),
        flush=True,
    )
    if part:
        for rule in ("raw_4", "raw_8", "M2_7"):
            d = x[within(x, mainperiod(rule))]
            t, e = run(
                m,
                orders(d, rule),
                replace(CASES["base"], capacity="tape"),
                risk=True,
                details=True,
            )
            print(
                rule,
                len(t),
                t.net.sum(),
                (t.lots < t.want).sum(),
                t.wait_out.sum(),
                e.action.value_counts().to_dict(),
                flush=True,
            )
        return
    csv(audit, "ticks_vs_candles.csv.gz")
    analyze(m, x)


if __name__ == "__main__":
    main()
