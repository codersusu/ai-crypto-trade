"""Small 19 weekday extension on the historical community admission calendar.
All online material is public, read-only exchange data. No order APIs.
"""

import argparse
import hashlib
import io
import json
import urllib.parse
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd

from account import CASES, Book
from agg import request
from base import HERE, HOURS, OUT, SRC, TEMP, N, digest, frame, opens, read, save
from controls import decisions

DEC = pd.Timestamp("2026-12-01")
A = int(DEC.value // 1000000)
DAY = 86400000
CALENDAR = "rank_dec_admit.csv.gz"
TARGET = TEMP / "dec"
MAJORS = ("BTC", "ETH")
RULES = ["B2", "B36", "U36", "C36", "ALT", "KEEP"]


def code(s):
    return s.rstrip("@") + "USDT"


def key(day):
    return DEC + pd.Timedelta(days=int(day))


def endpoint(sym, d, kind):
    s = urllib.parse.quote(code(sym))
    if kind == "fee":
        return "https://fapi.binance.com/fapi/v1/fundingRate?" + urllib.parse.urlencode(
            dict(
                symbol=code(sym),
                startTime=A - DAY,
                endTime=A + 27 * DAY - 1,
                limit=1000,
            )
        )
    k = "klines" if kind == "1m" else "markPriceKlines"
    return f"https://data.binance.vision/data/futures/um/daily/{k}/{s}/{kind}/{s}-{kind}-{key(d).date()}.zip"


def download(task):
    s, d, k = task
    assert code(s).isalnum()
    loc = endpoint(s, d, k)
    path = TARGET / hashlib.sha256(loc.encode()).hexdigest()[:18]
    check = path.with_suffix(".sha")
    if not (path.exists() and check.exists()):
        data = request(loc)
        sha = hashlib.sha256(data).hexdigest()
        if k != "fee":
            assert request(loc + ".CHECKSUM").decode().split()[0] == sha
        else:
            assert len(json.loads(data)) > 0
        path.write_bytes(data)
        check.write_text(sha)
    else:
        sha = check.read_text()
        assert sha == digest(path)
    return dict(symbol=s, day=d, kind=k, bytes=path.stat().st_size, sha256=sha, url=loc)


def fetch(tasks, workers):
    out = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs = {pool.submit(download, t): t for t in sorted(tasks)}
        for j, q in enumerate(as_completed(jobs)):
            try:
                out.append(q.result())
            except Exception as e:
                print("error", jobs[q], e, flush=True)
            if (j + 1) % 100 == 0:
                print("verified", j + 1, len(tasks), flush=True)
    assert len(out) == len(tasks)
    return sorted(out, key=lambda a: (a["kind"], a["day"], a["symbol"]))


def data(s, d, kind):
    loc = endpoint(s, d, kind)
    return (TARGET / hashlib.sha256(loc.encode()).hexdigest()[:18]).read_bytes()


def bars(s, d, kind):
    raw = data(s, d, kind)
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        assert len(z.namelist()) == 1
        b = z.read(z.namelist()[0]).lstrip(b"\xef\xbb\xbf")
    y = pd.read_csv(
        io.BytesIO(b),
        header=None,
        skiprows=int(not b[:1].isdigit()),
        dtype=float,
        usecols=list(range(11)),
    ).drop_duplicates()
    minute = 1 if kind == "1m" else 5
    stamps = np.arange(0, DAY, minute * 60000) + A + d * DAY
    assert np.array_equal(y[0], stamps) and np.array_equal(
        y[6], stamps + 60000 * minute - 1
    ), (s, d, kind)
    a = y[[1, 2, 3, 4, 5, 7, 8, 9, 10]].to_numpy()
    o, h, lo, c, v, q, n, b, bq = a.T
    assert (
        np.isfinite(a).all()
        and (h >= np.maximum(o, c)).all()
        and (lo <= np.minimum(o, c)).all()
        and (lo > 0).all()
    )
    if kind == "1m":
        assert (
            (b <= v + 1.0e-7)
            & (bq <= q + 1.0e-5)
            & ((q == 0) == (v == 0))
            & (q >= lo * v - 1.0e-5)
            & (q <= h * v + 1.0e-5)
        ).all()
    return a


def calendar():
    table = frame(HERE.parent / "community" / "tables" / CALENDAR)
    days = pd.to_datetime(table.execution)
    d = (days - DEC).dt.days
    assert (days - pd.to_datetime(table["asof"])).dt.days.eq(2).all()
    assert table.groupby("execution").size().eq(36).all()
    z = table[(d >= 0) & (days.dt.weekday < 5)].copy()
    old = opens()
    assert old.date.max() == "2026-11-30"
    last = old[old.date == "2026-11-30"].sort_values("rank")
    assert np.array_equal(
        table[table.execution == "2026-11-30"].sort_values("rank").symbol,
        last.symbol.map(code),
    )
    assert not z.symbol.isin(["PNUTUSDT", "LYNUSDT", "GUAUSDT", "FLEXUSDT"]).any()
    z["symbol"] = z.symbol.str[:-4]
    z["day"] = d.loc[z.index]
    assert (z.groupby("day").symbol.nunique() == 36).all() and z.day.nunique() == 19
    z["priority"] = z.symbol.map({"BTC": 0, "ETH": 1}).fillna(2)
    x = (
        z.sort_values(["day", "priority", "rank"])
        .reset_index(drop=True)
        .rename(columns={"execution": "date"})
    )
    x["pool"] = np.arange(len(x)) % 36 + 1
    assert (x.symbol.iloc[::36] == "BTC").all() and (
        x.symbol.iloc[1::36] == "ETH"
    ).all()
    x["t"] = 900
    x["oid"] = np.arange(len(x))
    return x.drop(columns=["priority"])


def scheduled(x):
    first = opens()
    keep = "symbol oid ret amount bars".split()
    z = pd.concat([first[keep], x[keep]], ignore_index=True)
    z["oid"] = np.arange(len(z))
    f, _ = decisions(z)
    feat = f.tail(len(x)).reset_index(drop=True)
    feat["multiple"] = x.ret.abs() / feat.scale
    # Only use the pre-announced subset. No macro rule or consensus data needed.
    ratio = x.ret.abs().to_numpy().reshape(-1, N)
    score = feat.multiple.to_numpy().reshape(-1, N)
    mature = feat.scale.notna().to_numpy().reshape(-1, N)
    rows = np.arange(len(ratio)) * N
    hits = ratio >= 0.006

    def pick(value, valid):
        j = np.where(valid, value, -np.inf).argmax(1)
        return np.where(valid.any(1), rows + j, -1)

    both = np.isfinite(ratio[:, :2]).all(1)
    asset = np.arange(N)
    base = pick(ratio, hits & both[:, None] & (asset < 2))
    c = pick(score, hits & mature)
    alt = pick(
        score,
        hits
        & mature
        & (asset >= 2)
        & (score >= 3)
        & (base < 0)[:, None]
        & both[:, None],
    )
    u = pick(ratio, hits & mature)
    p = pd.DataFrame(
        dict(
            B2=base,
            B36=pick(ratio, hits),
            U36=u,
            C36=c,
            ALT=alt,
            KEEP=np.where(base >= 0, base, alt),
        )
    )
    return feat, p


def step(y):
    w = y[:, [4, 7]]
    scale = 1 if np.max(w) > 1.0e12 else 10**6
    assert (w[:, 0] > 0).sum() >= 720
    return np.gcd.reduce(np.rint(w * scale).astype("i8").ravel()) / scale


def export(workers):
    TARGET.mkdir(exist_ok=True, parents=True)
    x = calendar()
    tasks = {(s, d - delta, "1m") for s, d in zip(x.symbol, x.day) for delta in [0, 1]}
    manifests = fetch(tasks, workers)
    history = {(s, d): bars(s, d, k) for s, d, k in sorted(tasks)}
    features = []
    for a in x.itertuples():
        today = history[a.symbol, a.day]
        prev = history[a.symbol, a.day - 1]
        complete = int((today[865:900, 4] > 0).sum())
        combined = np.vstack([prev[900:], today[:900]])
        close = today[899, 3]
        price = today[869, 3]
        features.append(
            dict(
                step=step(prev),
                start=price,
                close=close,
                bars=complete,
                ret=close / price - 1 if complete == 35 else np.nan,
                amount=today[870:900, 5].sum(),
                ratio=combined[:, 1].max() / combined[:, 2].min(),
                allowed=True,
                terminal=9999,
            )
        )
    x = pd.concat([x, pd.DataFrame(features)], axis=1)
    save(x, SRC / "later_opens.csv.gz")
    feat, p = scheduled(x)
    ids = np.unique(p.to_numpy())
    ids = ids[ids >= 0]
    z = x.loc[ids]
    todo = {(a.symbol, a.day, "5m") for a in z.itertuples()} | {
        (s, -1, "fee") for s in z.symbol.unique()
    }
    manifests += fetch(todo, workers)
    save(pd.DataFrame(manifests), SRC / "later_archives.csv.gz")
    save(
        pd.DataFrame(
            [
                dict(
                    name=CALENDAR,
                    sha256=digest(HERE.parent / "community" / "tables" / CALENDAR),
                )
            ]
        ),
        SRC / "later_rank.csv",
    )
    make_market(z, history)


def make_market(z, history):
    # The latest planned slot ends at 23:06 UTC. Keep the whole final hour.
    # An unclosed position causes a hard failure in the same engine.
    funds = []
    marks = []
    quotes = [[] for _ in range(4)]
    for a in z.itertuples():
        mark = bars(a.symbol, a.day, "5m")[180:]
        assert len(mark) == 108
        marks.append(mark[:, [2, 1]])
        events = json.loads(data(a.symbol, -1, "fee"))
        f = np.zeros((9, 6))
        assert all(obj["symbol"] == code(a.symbol) for obj in events)
        ts = np.array([v["fundingTime"] for v in events])
        assert (np.diff(ts) > 0).all() and (np.diff(ts) < (8 * 60 + 1) * 60000).all()
        assert ts[0] <= A - 15 * 3600000 and ts[-1] >= A + 27 * DAY - 9 * 3600000
        for e in events:
            h, offset = divmod(
                e["fundingTime"] - (A + a.day * DAY + 900 * 60000), 3600000
            )
            if 1 <= h < 9:
                assert offset < 60000 and f[h, 5] == 0
                price = float(e.get("markPrice") or 0)
                assert price > 0
                f[h] = [float(e["fundingRate"]), offset, price, 0.0, 0.0, 1.0]
        assert f[:, 5].sum() > 0
        funds.append(f)
        k = history[a.symbol, a.day]
        value = np.divide(k[:, 5], k[:, 4], out=np.zeros(len(k)), where=k[:, 4] > 0)
        obs = np.column_stack([k[:, 0], value, k[:, 4]])
        for i, h in enumerate((0, *HOURS)):
            j = 900 + h * 60
            quotes[i].append(obs[j : j + 60])
    ticks = np.rint(np.vstack(marks) * 1e8).astype("<i8")
    n = len(z)
    # No independent 5m cross-check in this extension. Flag each window unknown.
    np.savez_compressed(
        SRC / "later.npz",
        oid=z.oid.to_numpy(),
        marks=np.diff(ticks, axis=0, prepend=0),
        fund=np.vstack(funds),
        terminal_px=np.zeros(n),
        conflict=np.full(n * 108, -1, dtype="i1"),
        hour_ptr=np.arange(n + 1, dtype="i8") * 9,
        offsets=np.arange(4 * n + 1, dtype="i8") * 60,
        quotes=np.vstack([np.vstack(col) for col in quotes]),
    )


def analyze():
    x = read("later_opens", SRC)
    feat, p = scheduled(x)
    a = p.U36.to_numpy()
    p["U36_range"] = np.where(
        (a >= 0) & (x.ratio.to_numpy()[np.maximum(a, 0)] < 2), a, -1
    )
    b = Book(override=(x, feat, p, SRC / "later.npz"))
    out = []
    ledgers = []
    for rule in p.columns:
        for h in HOURS:
            for scenario in ["base", "joint"]:
                ids = b.effective[rule]
                v = b.path(ids, h, CASES[scenario])
                stats = b.summary(ids, v, (0, 27))
                stats.pop("cagr")
                stats.pop("conflict")
                out.append(dict(rule=rule, hours=h, case=scenario, **stats))
                ledgers.append(
                    b.ledger(ids, v).assign(rule=rule, hours=h, case=scenario)
                )
    save(pd.DataFrame(out), OUT / "later.csv")
    save(pd.concat(ledgers, ignore_index=True), OUT / "later_ledger.csv.gz")
    print(
        pd.DataFrame(out).query("case=='base' and hours==8")[
            ["rule", "signals", "trades", "net", "dd"]
        ]
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--export", action="store_true")
    p.add_argument("--workers", type=int, default=5)
    opts = p.parse_args()
    if opts.export:
        export(opts.workers)
    analyze()
