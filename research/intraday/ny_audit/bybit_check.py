"""Longer paired execution check using the previous round's frozen V5 archive.

Local signals use only contract prices (no synthetic Bybit order flow). Models
and dual-flow exits originate on Binance and are explicitly labeled as such.
"""

from dataclasses import replace
import hashlib
import time
import argparse

import numpy as np
import pandas as pd
import orjson
import zstandard as zstd
from common import T, CACHE, OLD, SRC, MAJORS, minute, ms, csv, get, cache_bytes
from sim import CASES, MARK_OFFSET, Market, run, stats
from opportunities import within, panel, WINDOWS
from performance import CORE, decisions, deletions
from baselines import orders

SPAN = ("2024-01-04", "2026-12-01")
SOURCE = OLD / "sources" / "bybit_v5.csv.gz"
FIELDS = {"m1": "o h l c v q".split(), "mark1": "o h l c".split()}


def response(row, download):
    key = f"{row.asset}_{row.kind}_{row.start}_{row.stop}.zst"
    fresh = CACHE / "v5" / key
    old = OLD / "cache" / "bybit" / key
    path = old if old.is_file() else fresh
    if row.kind == "filters":
        # Current contract metadata can change. Pin this public response.
        chunk = (SRC / f"bybit_{row.asset}_filters.json").read_bytes()
        assert hashlib.sha256(chunk).hexdigest() == row.sha256
    elif path.is_file():
        chunk = zstd.ZstdDecompressor().decompress(path.read_bytes())
    else:
        if not download:
            raise FileNotFoundError(
                "missing previous V5 cache, run bybit_check.py --fetch"
            )
        time.sleep(0.36)
        chunk = get(row.url)
    obj = orjson.loads(chunk)
    assert obj["retCode"] == 0 and obj["result"]["category"] == "linear"
    digest = hashlib.sha256(orjson.dumps(obj["result"])).hexdigest()
    if digest != row.payload_sha:
        raise ValueError(("changed public data", row.url, digest, row.payload_sha))
    if row.kind != "filters" and not path.is_file():
        cache_bytes(fresh, zstd.ZstdCompressor(level=7).compress(chunk))
    return obj["result"]["list"][::-1]


class Bybit(Market):
    def __init__(self, fetch=False):
        meta = pd.read_csv(SOURCE)
        self.mode = "bybit"
        self.bars, self.mark, self.fund, self.rules = {}, {}, {}, {}
        self.summary = []
        for s in MAJORS:
            local = meta.loc[meta.asset == s]
            for k in ("filters", "m1", "mark1", "fund"):
                d = local[local.kind == k].sort_values("start")
                assert not d.empty and (d.start.values[1:] == d.stop.values[:-1]).all()
                values = []
                for r in d.itertuples():
                    packet = response(r, fetch)
                    assert len(packet) == r.records
                    values.extend(packet)
                if k == "filters":
                    assert len(values) == 1 and values[0]["symbol"] == s + "USDT"
                    rule = values[0]["lotSizeFilter"]
                    lot, mn = float(rule["qtyStep"]), float(rule["minNotionalValue"])
                    assert lot == float(rule["minOrderQty"])
                    self.rules[s] = (lot, mn)
                    continue
                summary = dict(
                    asset=s,
                    kind=k,
                    pages=len(d),
                    records=len(values),
                    first=d.start.iloc[0],
                    end=d.stop.iloc[-1],
                )
                assert summary["first"] == ms("2024-01-03") and summary["end"] == ms(
                    SPAN[1]
                )
                if k == "fund":
                    t = np.array(
                        [int(p["fundingRateTimestamp"]) for p in values], dtype=np.int64
                    )
                    assert all(p["symbol"] == s + "USDT" for p in values)
                    assert np.all(np.diff(t) == 28800000) and np.all(t % 60000 == 0)
                    assert (
                        t[0] == summary["first"] and t[-1] + 28800000 == summary["end"]
                    )
                    cat = self.mark[s]
                    i = (t - ms("2021-01-01")) // 60000
                    self.fund[s] = dict(
                        ms=t,
                        rate=np.array([float(p["fundingRate"]) for p in values]),
                        price=cat["o"][i],
                        mark_open=cat["o"][i],
                        mark_high=cat["h"][i],
                        mark_low=cat["l"][i],
                        proxy=np.ones(len(i), bool),
                    )
                    csv(pd.DataFrame(self.fund[s]), "bybit_" + s + "_rates.csv.gz", SRC)
                else:
                    v = np.asarray(values, dtype=float)
                    assert (
                        np.isfinite(v).all()
                        and (v[:, 1:5] > 0).all()
                        and (v[:, 5:] >= 0).all()
                    )
                    t = v[:, 0].astype(np.int64)
                    assert np.all(np.diff(t) > 0) and np.all(t % 60000 == 0)
                    assert t[0] >= summary["first"] and t[-1] < summary["end"]
                    off = 0 if k == "m1" else MARK_OFFSET
                    n = minute(SPAN[1]) - off
                    target = self.bars if k == "m1" else self.mark
                    target[s] = {}
                    for col, key in enumerate(FIELDS[k], 1):
                        z = np.full(n, np.nan)
                        z[(t - ms("2020-02-01")) // 60000 - off] = v[:, col]
                        target[s][key] = z
                    summary.update(
                        absent=(summary["end"] - summary["first"]) // 60000 - len(t),
                        no_volume=(v[:, 5] == 0).sum() if k == "m1" else 0,
                    )
                self.summary.append(summary)
                print(summary, flush=True)
        csv(self.summary, "bybit_pages.csv", SRC)

    def minimum(self, p):
        return self.rules[p.asset][1]

    def step(self, p):
        return self.rules[p.asset][0]


def alignment(m):
    d = pd.read_csv(T / "calendar.csv.gz", float_precision="round_trip")
    d = d[d.weekday & within(d, SPAN)].reset_index(drop=True)
    b = panel(d, {k: pd.DataFrame(v) for k, v in m.bars.items()})
    joined = d[["date", "t", "asset", "side", "r", "signal"]].merge(
        b.drop(columns=["time_utc", "xnys", "weekday"]),
        on=["date", "t"],
        suffixes=("_bn", "_by"),
        validate="one_to_one",
    )
    joined["same"] = (
        joined.signal_bn
        & joined.signal_by
        & (joined.side_bn == joined.side_by)
        & (joined.asset_bn == joined.asset_by)
    )
    csv(joined, "bybit_alignment.csv.gz")
    z = decisions()
    z = z[within(z, SPAN)].copy()
    z["price"] = [m.bars[r.asset]["c"][r.t - 1] for r in z.itertuples()]
    assert np.isfinite(z.price).all()
    return z, b[b.signal].copy()


def test(m, bn, by, tape=False):
    key = "byfills" if tape else "bybit"
    records = []
    books = []
    flows = []
    for source, signal, rules in [("binance", bn, CORE), ("bybit", by, CORE[:3])]:
        for rule in rules:
            spans = {
                "overlap": SPAN,
                "late": WINDOWS["late"],
                "2024": (SPAN[0], "2025-01-01"),
                "2025": ("2025-01-01", "2026-01-01"),
                "2026": ("2026-01-01", SPAN[1]),
            }
            for label, span in spans.items():
                todo = orders(signal[within(signal, span)], rule)
                for case, c in CASES.items():
                    if case != "base" and label not in ("late", "overlap"):
                        continue
                    tag = dict(signal_source=source, period=label, rule=rule, case=case)
                    cfg = replace(
                        c, fee=c.fee * 1.1, capacity="tape" if tape else "minute"
                    )
                    full = label in ("overlap", "late") and (not tape or case == "base")
                    t, e = run(m, todo, cfg, risk=True, details=full)
                    records.append(dict(**tag, **stats(t, span)))
                    if full:
                        books.append(t.assign(**tag))
                        flows.append(e.assign(**tag))
                        if case == "base":
                            for what, dates in deletions(t).items():
                                if what in ("one", "five", "month"):
                                    test, _ = run(
                                        m,
                                        [p for p in todo if p.date not in dates],
                                        cfg,
                                        risk=True,
                                    )
                                    records.append(
                                        dict(
                                            **{**tag, "case": "remove_" + what},
                                            removed="|".join(sorted(dates)),
                                            **stats(test, span),
                                        )
                                    )
    csv(records, key + "_performance.csv")
    csv(pd.concat(books), key + "_trades.csv.gz")
    csv(pd.concat(flows), key + "_events.csv.gz")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--fetch", action="store_true")
    venue = Bybit(p.parse_args().fetch)
    test(venue, *alignment(venue))
