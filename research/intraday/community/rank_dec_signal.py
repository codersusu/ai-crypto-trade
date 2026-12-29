"""Check the December input series and apply the previously fixed trigger."""

from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
import gzip
import io
import json
from urllib.error import HTTPError
import urllib.request

import numpy as np
import pandas as pd

from rank_decision import HOME, START, STOP, DIGITS
from public_data import T, SRC, acquire, unpack, spec
from market import csv
from quotes import sha, epoch_ms
from notices import text_content

CUT = pd.Timestamp("2026-12-15 11:15", tz="UTC")
CLOSED = {
    "PNUTUSDT": "2026-12-16 11:30",
    "LYNUSDT": "2026-12-17 09:00",
    "GUAUSDT": "2026-12-17 09:00",
}
URL = "https://www.binance.com/bapi/composite/v1/public/cms/article/detail/query?articleCode="
TERMS = {
    "5509303d02154d9295146ce0a4a3177f": 1797333291164,
    "3cfd3dbd6ace44f9885947067f3a7c61": 1798015502223,
}
HOLD = 240
DAYS = (STOP - START).days
RANGE = pd.date_range(START, STOP, inclusive="left")


def rules():
    docs = []
    for code, t in TERMS.items():
        path = HOME / f"close_{code}.json"
        if not path.exists():
            with urllib.request.urlopen(URL + code, timeout=25) as response:
                raw = response.read()
            if raw[:2] == b"\x1f\x8b":
                raw = gzip.decompress(raw)
            path.write_bytes(raw)
        body = json.loads(path.read_bytes())["data"]
        doc = text_content(json.loads(body["body"]))
        assert body["code"] == code and str(body["version"]) == "1"
        assert (
            int(body["publishDate"]) == t and int(body.get("lastUpdateTime") or 0) <= t
        )
        if code.startswith("5509"):
            assert all(s in doc and term in doc for s, term in CLOSED.items())
            assert (
                CUT.strftime("%Y-%m-%d %H:%M") in doc
                and "non-reduce only orders" in doc
            )
        else:
            assert "FLEXUSDT" in doc and "2026-12-29 15:30" in doc
        docs.append(
            dict(
                code=code,
                published=t,
                title=body["title"],
                url=URL + code,
                sha256=sha(path),
            )
        )
    return docs


def restricted(s, target):
    if s not in CLOSED:
        return False
    known = list(TERMS.values())[0] + 15 * 60000
    return target + 62000 >= CUT.value // 10**6 or (
        target >= known
        and target + 62000 + (HOLD + 5) * 60000
        >= pd.Timestamp(CLOSED[s], tz="UTC").value // 10**6
    )


def bars(item):
    s, day, kind = item
    tag = str(day)
    mins = 1 if kind in ("premium1", "m1") else 5
    start = epoch_ms(day)
    size = 1440 // mins
    v = np.full((size, 9), np.nan)
    path, url = spec(kind, s, tag)
    try:
        log = acquire(kind, s, tag)
    except HTTPError as ex:
        if ex.code != 404:
            raise
        return v, dict(
            kind=kind,
            tag=tag,
            symbol=s,
            bytes=0,
            url=url,
            sha256="absent",
            rows=0,
            usable=0,
        )
    data = unpack(path)
    frame = pd.read_csv(
        io.BytesIO(data),
        header=None,
        skiprows=int(not data[:1].isdigit()),
        usecols=range(11),
        dtype=float,
    )
    n = len(frame)
    frame = frame.drop_duplicates()
    dt = frame[0] - start
    interval = 60000 * mins
    assert (dt % interval == 0).all() and (dt // interval).between(0, size - 1).all()
    ok = (frame[6] == frame[0] + interval - 1) & ~frame[0].duplicated(keep=False)
    ok &= (frame[2] >= frame[[1, 4]].max(axis=1)) & (
        frame[3] <= frame[[1, 4]].min(axis=1)
    )
    ok &= np.isfinite(frame[[1, 2, 3, 4]]).all(axis=1)
    if kind in ("m1", "mark"):
        ok &= frame[3] > 0
    if kind == "m1":
        ok &= (
            (frame[[5, 7, 8, 9, 10]] >= 0).all(axis=1)
            & (frame[9] <= frame[5])
            & (frame[10] <= frame[7])
        )
    v[dt[ok].to_numpy(dtype=np.int64) // interval] = frame.loc[
        ok, [1, 2, 3, 4, 5, 7, 8, 9, 10]
    ].to_numpy()
    return v, log | dict(rows=n, usable=int(ok.sum()))


def download(tasks):
    panel = {}
    logs = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        for i, (job, (a, doc)) in enumerate(zip(tasks, pool.map(bars, tasks)), 1):
            panel[job] = a
            logs.append(doc)
            if i % 50 == 0 or i == len(tasks):
                print("zips", i, len(tasks), flush=True)
    return panel, pd.DataFrame(logs)


def signal_day(book, s, day):
    earlier = day - timedelta(days=1)
    five = np.r_[
        book[s, earlier, "premium"][-3:, 3], book[s, day, "premium"][:-3, 3]
    ].reshape(96, 3)
    one = np.r_[
        book[s, earlier, "premium1"][-15:, 3], book[s, day, "premium1"][:-15, 3]
    ].reshape(96, 3, 5)[:, :, 4]
    diff = (np.abs(one - five) > 1e-10).sum(axis=1)
    # Retain five-minute values if present, one-minute terminal values only to fill gaps.
    merged = np.where(np.isfinite(five), five, one)
    avg = merged.mean(axis=1)
    side = np.where(np.isfinite(avg) & (np.abs(avg) >= 0.003), -np.sign(avg), 0).astype(
        int
    )
    return avg, side, np.isfinite(five).sum(1), np.isfinite(one).sum(1), diff


def main():
    csv(pd.DataFrame(rules()), SRC / "rank_dec_closure.csv")
    z = pd.read_csv(T / "rank_dec_admit.csv.gz")
    z = z[(z.execution >= str(START)) & z["rank"].isin(DIGITS)].copy()
    assert len(z) == 81
    z["date"] = pd.to_datetime(z.execution).dt.date
    tasks = sorted(
        {
            (s, day - timedelta(days=lag), kind)
            for s, day in zip(z.symbol, z.date)
            for lag in (0, 1)
            for kind in ("premium", "premium1")
        }
    )
    data, logs = download(tasks)
    rows = []
    for p in z.itertuples(index=False):
        s, day = p.symbol, p.date
        d = (day - START).days
        value, signed, n, one, diff = signal_day(data, s, day)
        for t in range(96):
            target = epoch_ms(day) + t * 900000
            rows.append(
                dict(
                    symbol=s,
                    day=d,
                    date=day,
                    rank=p.rank,
                    slot=t,
                    anchor=d * 86400 + t * 900,
                    five=n[t],
                    one=one[t],
                    mismatches=diff[t],
                    visible=int(np.isfinite(value[t])),
                    premium_bp=1e4 * value[t],
                    signal=signed[t],
                    restricted=int(restricted(s, target)),
                    too_late=int(target >= epoch_ms(STOP) - 5 * 3600 * 1000),
                )
            )
    q = pd.DataFrame(rows).sort_values(["anchor", "rank"]).reset_index(drop=True)
    q["action"] = q.signal * (1 - q.restricted) * (1 - q.too_late)
    q["event"] = q.index
    assert len(q) == 7776
    print(
        "available",
        q.visible.sum(),
        "disagree",
        q.mismatches.sum(),
        "signals",
        q.signal.abs().sum(),
        "actions",
        q.action.abs().sum(),
        flush=True,
    )
    print(q[q.signal != 0].groupby("symbol").size().to_dict(), flush=True)
    csv(logs, SRC / "rank_dec_premium.csv.gz")
    csv(q, T / "rank_dec_inputs.csv.gz")


if __name__ == "__main__":
    main()
