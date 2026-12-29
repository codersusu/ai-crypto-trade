"""Bybit allLiquidation vs Binance snapshots on identical UTC sampling dates.

Observational markouts, not executable portfolios. Neither reference numbers
in forced-order messages nor the price on a later trade are execution prices.
"""

from __future__ import annotations

import argparse
import numpy as np
import pandas as pd
from byforce_data import DAYS, ROOT, FEATURES
from byforce_feed import OUT, A, B, COLS, HEALTH
from maker import threshold, read
from quotes import V1, sha, epoch_ms, targets
from public_data import T, CACHE, SRC
from market import csv
import field
import snapshots as sn

VENUES = ("Bybit", "Binance")


def read_history():
    b = pd.read_csv(SRC / "byforce_archives.csv").set_index("day")
    a = pd.read_csv(V1 / "sources" / "events.csv").set_index("file")
    assert len(b) == len(DAYS)
    for day in DAYS:
        k = str(day)
        u = ROOT / (k + ".csv.gz")
        rec = b.loc[k]
        assert sha(u) == rec.digest
        path = "bnliq/" + k[:7] + ".csv.gz"
        f = V1 / "cache" / path
        assert sha(f) == a.loc[path, "sha256"]
        # The normalized price for Bybit is the reported bankruptcy price.
        # Tardis has already converted the liquidated position side.
        v = pd.read_csv(u, usecols=FEATURES)
        assert len(v) == rec.records
        d = pd.read_csv(f, usecols=FEATURES)
        yield day, dict(Bybit=v, Binance=d)


def cases():
    ids = sorted(list(targets("td")) + list(targets("rank")))
    for day, data in read_history():
        start = epoch_ms(day) * 1000
        mask = [(s, r) for dt, s, r in ids if dt == day]
        assert len(set(mask)) == len(mask) == 5 and {r for _, r in mask} == {
            1,
            2,
            6,
            18,
            36,
        }
        for sym, rank in mask:
            i, a, _, _ = read(day, sym)
            assert i["group"] == rank
            get = sn.historical_book(a, day)
            for venue, x in data.items():
                source = x[x.symbol.eq(sym)]
                tag = dict(provider=venue, **sn.header(sym, rank, day))
                hits, stats = sn.select(
                    source,
                    start,
                    start + sn.DAY,
                    250 if rank <= 2 else 50,
                    i["step"],
                    threshold(sym, day),
                )
                yield tag, hits, stats, get
        print("day", day, flush=True)


def normalized(q, clock, start, stop):
    shift, _ = field.correction(clock, q.recv.to_numpy("i8"))
    ok = np.isfinite(shift)
    assert ok.all(), "clock missing"
    u = q.copy()
    u["local_timestamp"] = np.ceil((u.recv + shift) * 1000).astype("i8")
    u["timestamp"] = u["update"].astype("i8") * 1000
    return u[
        u.local_timestamp.ge(start * 1000) & u.local_timestamp.lt(stop * 1000)
    ].copy()


def field_cases(start, stop, path, probe):
    folders = [p for p in sorted(OUT.iterdir()) if p.is_dir() and p.name.isdigit()]
    assert folders
    raw = []
    receipts = []
    for f in folders:
        h = pd.read_csv(f / "health.csv")
        assert list(h.columns) == HEALTH and h.recv.is_monotonic_increasing
        if not probe:
            assert h.event.isin(
                {"attempt", "accepted", "heartbeat", "interrupted", "end"}
            ).all()
        hb = h[h.event.isin(["accepted", "heartbeat", "end"])]
        section = hb[hb.recv.between(start, stop)].copy()
        instants = np.r_[start, section.recv.values, stop]
        q = pd.read_csv(
            f / "stream.csv", dtype={"side": str, "amount": float, "bankruptcy": float}
        )
        assert list(q.columns) == COLS
        if len(q):
            assert q.recv.is_monotonic_increasing and q.side.isin(["sell", "buy"]).all()
            assert q.symbol.isin(field.SYMS).all()
            assert not q.duplicated(["batch", "row"]).any()
        raw.append(q)
        receipts.append(
            dict(
                run=f.name,
                records=len(q),
                attempts=h.event.eq("attempt").sum(),
                received=h.event.eq("accepted").sum(),
                first=int(hb.recv.min()),
                last=int(hb.recv.max()),
                heartbeats=h.event.eq("heartbeat").sum(),
                interruptions=h.event.eq("interrupted").sum(),
                largest_gap=np.diff(instants).max(),
                duration_ms=stop - start,
                health=sha(f / "health.csv"),
                stream=sha(f / "stream.csv"),
            )
        )
    if not probe:
        csv(pd.DataFrame(receipts), SRC / "byforce_capture.csv")
    clock = field.clock_fit(field.read("sync", stop))
    by = normalized(
        pd.concat(raw, ignore_index=True).rename(columns={"bankruptcy": "price"}),
        clock,
        start,
        stop,
    )
    force = field.read("force", stop)
    f = force[
        force.X.isin(["FILLED", "EXPIRED"])
        & force.z.gt(0)
        & force.recv.ge(start - 5000)
    ].copy()
    f["side"] = f.S.str.lower()
    f = f.rename(
        columns={
            "T": "update",
            "E": "sent",
            "z": "amount",
            "ap": "price",
            "s": "symbol",
        }
    )
    bn = normalized(f, clock, start, stop)
    book = field.read("book", stop)
    book = book[book["T"].ge(start - 5000) & book["T"].lt(stop)]
    rules = pd.read_csv(SRC / "filters.csv").set_index("symbol")
    latency = []
    for venue, raw in (("Binance", bn), ("Bybit", by)):
        for s in field.SYMS:
            u = raw[raw.symbol.eq(s)]
            event = u["sent"] - u["update"]
            rx = u.local_timestamp / 1000 - u.sent
            lag = rx + event
            latency.append(
                dict(
                    provider=venue,
                    symbol=s,
                    observed=len(u),
                    negative_gen=(event < 0).sum(),
                    negative_wire=(rx < 0).sum(),
                    negative_total=(lag < 0).sum(),
                    after2s=(lag > 2000).sum(),
                    **field.qs(event, "generate"),
                    **field.qs(rx, "arrive"),
                    **field.qs(lag, "total"),
                )
            )
            inst = rules.loc[s]
            tag = dict(provider=venue, **sn.header(s, int(inst.rank_20261130), "field"))
            v, summary = sn.select(
                u,
                start * 1000,
                stop * 1000,
                250 if tag["asset"] != "alts" else 50,
                inst.step,
                inst.minnotional,
                inst.minqty,
                inst.maxqty,
            )
            yield tag, v, summary, sn.field_book(book[book.s.eq(s)])
    csv(pd.DataFrame(latency), path / "byforce_field_latency.csv")


def paired(x, boot):
    """Same dates and same resampled day indices. Events themselves differ."""
    cols = ["asset", "depth", "rule", "delay"]
    result = []
    for keys, g in x.groupby(cols):
        rows = dict(zip(cols, keys))
        groups = [
            g[g.provider.eq(v)].groupby("day")[["paired", "sum_net"]].sum()
            for v in VENUES
        ]
        assert groups[0].index.equals(groups[1].index)
        days = len(groups[0])
        vals = []
        draws = []
        n = []
        if boot:
            rng = np.random.default_rng(sn.SEED)
            w = rng.multinomial(days, np.full(days, 1 / days), size=sn.N)
        for t in groups:
            volume = int(t.paired.sum())
            n.append(volume)
            vals.append(float(t.sum_net.sum()) / volume if volume else np.nan)
            if boot:
                count = w @ t.paired.to_numpy()
                num = w @ t.sum_net.to_numpy()
                draws.append(
                    np.divide(
                        num, count, out=np.full(len(num), np.nan), where=count > 0
                    )
                )
        v = dict(
            **rows,
            dates=days,
            bybit=n[0],
            binance=n[1],
            bybit_net=vals[0],
            binance_net=vals[1],
            difference=vals[0] - vals[1],
        )
        if boot:
            delta = draws[0] - draws[1]
            ok = np.isfinite(delta)
            v["reps"] = ok.sum()
            if ok.any():
                v["lower"], v["upper"] = np.quantile(delta[ok], [0.025, 0.975])
        result.append(v)
    return pd.DataFrame(result)


def reproduce(df):
    cols = "symbol day rule delay depth".split()
    legacy = pd.read_csv(T / "snapshot_history_days.csv.gz", dtype={"delay": str})
    d = df[df.provider.eq("Binance")].drop(columns="provider")
    prior = legacy[legacy.day.isin(d.day)]
    assert len(d) == len(prior) == 21 * 5 * 20
    pd.testing.assert_frame_equal(
        prior.set_index(cols).sort_index(),
        d.set_index(cols).sort_index(),
        check_dtype=False,
        check_exact=False,
        atol=1.0e-7,
        rtol=1.0e-9,
    )


def run(mode, probe=False):
    history = mode == "history"
    path = CACHE / "preview" if probe else T
    path.mkdir(exist_ok=True, parents=True)
    if history:
        it = cases()
    else:
        if not probe:
            assert field.now() >= field.B + 5000
        it = field_cases(A - 600000 if probe else A, A if probe else B, path, probe)
    detail, coverage = [], []
    for tag, y, summary, get in it:
        coverage.append(dict(**tag, **summary))
        detail.extend(sn.runs(y, get, dict(**tag, signals=len(y))))
        if history and probe and len(coverage) >= 20:
            break
    df = pd.DataFrame(detail)
    if not probe:
        assert len(coverage) == (210 if history else 2 * len(field.SYMS))
        if history:
            reproduce(df)
    total = pd.concat(
        [
            sn.summarize(t.drop(columns="provider"), history).assign(provider=k)
            for k, t in df.groupby("provider")
        ],
        ignore_index=True,
    )
    base = str(path / f"byforce_{mode}")
    csv(df, base + "_days.csv.gz")
    csv(pd.DataFrame(coverage), base + "_coverage.csv")
    csv(total, base + ".csv")
    csv(paired(df, history), base + "_difference.csv")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=["history", "field"])
    cli.add_argument("--probe", action="store_true")
    args = cli.parse_args()
    run(args.mode, args.probe)
