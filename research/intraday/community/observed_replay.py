"""As-received strategy experiment. Public funding data only, no trading calls."""

from __future__ import annotations

import argparse
import gc
import json
import time
import urllib.request

import numpy as np
import pandas as pd

from bars import collapse
from field import A, read, clock_fit, milliseconds
from forward import SYMS, now
from public_data import CACHE, T, SRC, sha, FUND
from market import csv
from observed_rules import BEG, CUTOFF, NY, END, M, canonical, streams, applications
from observed_account import Book, Prints, Funding, CASES, simulate

RULES = ("NY_ORB", "RECLAIM", "SPIKE", "SCALP")
PROBE = milliseconds("2026-12-29T13:15:00+00:00")


def settlements(s, stop):
    root = CACHE / "observed_funding"
    root.mkdir(exist_ok=True, parents=True)
    file = root / f"{s}_{stop}.json"
    url = FUND + f"?symbol={s}&startTime={A}&endTime={stop - 1}&limit=1000"
    if not file.exists():
        for i in range(4):
            try:
                with urllib.request.urlopen(url, timeout=45) as r:
                    body = r.read()
                items = json.loads(body)
                if not isinstance(items, list):
                    raise ValueError("unexpected public funding response")
                if stop == END and not items:
                    raise ValueError(f"{s} missing funding records")
                file.write_bytes(body)
                break
            except (OSError, ValueError):
                if i == 3:
                    raise
                time.sleep(2**i)
    x = json.loads(file.read_bytes())
    assert len(x) < 1000 and all(r["symbol"] == s for r in x)
    t = np.array([r["fundingTime"] for r in x], "i8")
    mark = np.asarray([float(r["markPrice"]) for r in x])
    rate = np.asarray([float(r["fundingRate"]) for r in x])
    assert ((t >= A) & (t < stop)).all() and (np.diff(t) > 0).all()
    assert np.isfinite(mark).all() and np.isfinite(rate).all() and (mark > 0).all()
    receipt = dict(
        symbol=s, url=url, bytes=file.stat().st_size, sha256=sha(file), count=len(t)
    )
    records = [
        dict(symbol=s, time=k, mark=p, rate=r)
        for k, p, r in zip(t, mark, rate, strict=True)
    ]
    return Funding(t, mark * rate), receipt, records


def opening(x, s, source):
    out = []
    b = collapse(x.x, 15)
    for k in range(9):
        j = (NY - A) // (15 * M) + k
        if j >= len(b):
            break
        row = b.iloc[j]
        out.append(
            dict(
                symbol=s,
                stream=source,
                slot=k,
                end=NY + (k + 1) * 15 * M,
                known=x.key[j * 15 + 14],
                missing=np.count_nonzero(x.via[j * 15 : j * 15 + 15] == 0),
                open=row.open,
                high=row.high,
                low=row.low,
                close=row.close,
            )
        )
    return out


def evaluate(s, spec, data, clock, stop):
    begin, cut = (BEG, CUTOFF) if stop == END else (A + 60 * M, stop - 15 * M)
    fund, receipt, charges = settlements(s, stop)
    frames = {k: v[v.s == s] for k, v in data.items()}
    quotes = Book(frames["book"])
    t = canonical(frames["trade"], clock, stop)
    source = streams(frames["bar"], t, clock, stop)
    y = t.sort_values("known", kind="stable")
    prints = Prints(y.known.to_numpy("i8"), y["T"].to_numpy("i8"), y.p.to_numpy())
    signals, paths, fills, trades, ny = [], [], [], [], []
    for name, st in source.items():
        ny.extend(opening(st, s, name))
    for rule in RULES:
        groups = {
            channel: applications(z, rule, spec.tick, begin, cut)
            for channel, z in source.items()
        }
        for name, (orders, _, _) in groups.items():
            for o in orders:
                signals.append(dict(symbol=s, rule=rule, stream=name, **o))
        for scenario, c in CASES.items():
            tag = dict(symbol=s, rule=rule, scenario=scenario)
            summary, ledger, orders = simulate(
                groups[c.stream], groups["native"], spec, quotes, prints, fund, c, stop
            )
            z = source[c.stream]
            paths.append(
                dict(
                    **tag,
                    stream=c.stream,
                    step=spec.step,
                    route=c.transit,
                    depth=c.depth,
                    slip=c.slip,
                    minimum_delay=c.minimum,
                    missing_minutes=np.count_nonzero(z.via[: (cut - A) // M] == 0),
                    **summary,
                )
            )
            fills.extend([{**tag, **row} for row in orders])
            trades.extend([{**tag, **row} for row in ledger])
    return dict(
        performance=paths,
        signals=signals,
        fills=fills,
        trades=trades,
        ny=ny,
        rates=charges,
        funding_sources=[receipt],
    )


def run(probe=False):
    stop = PROBE if probe else END
    if now() < stop + 320_000:
        raise ValueError("Wait for the collector to close the ten-minute file.")
    target = CACHE / "preview" if probe else T
    target.mkdir(exist_ok=True, parents=True)
    spec = pd.read_csv(SRC / "filters.csv").set_index("symbol")
    clock = clock_fit(read("sync", stop))
    data = {k: read(k, stop) for k in ("bar", "trade", "book")}
    result = {}
    for s in SYMS:
        bundle = evaluate(s, spec.loc[s], data, clock, stop)
        for k, r in bundle.items():
            result.setdefault(k, []).extend(r)
        print(s, len(bundle["performance"]), "accounts checked", flush=True)
        gc.collect()
    assert len(result["performance"]) == len(SYMS) * len(RULES) * len(CASES)
    if not probe:
        assert len(result["ny"]) == 2 * len(SYMS) * 9
    for name, items in result.items():
        where = SRC if name == "funding_sources" and not probe else target
        if not items and probe:
            continue
        assert items, name
        csv(pd.DataFrame(items), where / ("observed_" + name + ".csv.gz"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--probe", action="store_true")
    run(cli.parse_args().probe)
