"""Trace historical eligibility corrections back to the exchange, without P&L.

The old files identify what was corrected. No old amount, flow score or
subsequent admission is used to infer the quantity of any trade. Recompute
amounts by multiplying prices by sizes before aggregating, just as in round 7.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import io
import json
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd

from archive import CACHE, ROOT, SOURCE, TABLE, URL, get, pair
from panel import DAY

OLD7 = ROOT / "results/round7"
DATA = ROOT / "research"
ARCH = CACHE / "admission_prints"
COMP = dict(method="gzip", mtime=0)


def corrections():
    select = pd.read_csv(
        OLD7 / "perp_changes.csv",
        usecols=["time", "symbol", "source"],
        keep_default_na=False,
    )
    select["day"] = pd.to_datetime(select.time, unit="ms").dt.strftime("%Y-%m-%d")
    select["origin"] = "changes7"
    fills = pd.read_csv(
        OLD7 / "interior_gaps.csv", usecols=["date", "symbol"], keep_default_na=False
    ).rename(columns={"date": "day"})
    new = pd.read_csv(
        DATA / "data9/trade_review.csv",
        usecols=["date", "symbol", "confirmed"],
        keep_default_na=False,
    )
    new = new[new.confirmed].rename(columns={"date": "day"})
    a = pd.concat(
        [
            select,
            fills.assign(origin="gaps7", source="aggTrades"),
            new.assign(origin="added9", source="trades"),
        ],
        ignore_index=True,
    )
    a["kind"] = np.where(a.source == "aggTrades", "aggTrades", "trades")
    a["pair"] = a.symbol.map(pair)
    s = a.pair
    a["url"] = (
        URL
        + "daily/"
        + a.kind
        + "/"
        + s
        + "/"
        + s
        + "-"
        + a.kind
        + "-"
        + a.day
        + ".zip"
    )
    old = pd.concat(
        [
            pd.read_csv(DATA / f, usecols=["url", "sha256"], keep_default_na=False)
            for f in ["data7/download_index.csv.gz", "data9/conflict_sources.csv"]
        ]
    )
    old = old[old.url.isin(a.url)].drop_duplicates()
    assert a.url.is_unique and not a.duplicated(["day", "pair"]).any()
    a = a.merge(
        old.rename(columns={"sha256": "old_digest"}),
        on="url",
        how="left",
        validate="one_to_one",
    )
    assert a.old_digest.str.len().eq(64).all()
    return a[
        ["day", "pair", "origin", "source", "kind", "url", "old_digest"]
    ].sort_values(["day", "pair"])


def measure(content, day, kind):
    dt = pd.Timestamp(day).value // 10**6
    cols = [0, 1, 2, 5, 6] if kind == "aggTrades" else [0, 1, 2, 4, 5]
    last = prior = None
    n = breaks = out_of_order = disorder = 0
    quote = volume = buy = 0.0
    close = np.nan
    with zipfile.ZipFile(io.BytesIO(content)) as z:
        assert len(z.namelist()) == 1
        with z.open(z.namelist()[0]) as file:
            header = not file.readline()[:1].isdigit()
        with z.open(z.namelist()[0]) as file:
            for a in pd.read_csv(
                file, usecols=cols, header=None, skiprows=int(header), chunksize=200000
            ):
                ids, p, qty, t, maker = [a[k].values for k in cols]
                assert maker.dtype == bool and np.all(p > 0) and np.all(qty > 0)
                assert ((t >= dt) & (t < dt + DAY)).all()
                di = np.diff(ids)
                breaks += int((di != 1).sum()) + int(
                    last is not None and ids[0] != last + 1
                )
                out_of_order += int((di <= 0).sum()) + int(
                    last is not None and ids[0] <= last
                )
                disorder += int((np.diff(t) < 0).sum()) + int(
                    prior is not None and t[0] < prior
                )
                last = ids[-1]
                prior = t[-1]
                n += len(a)
                q = p * qty
                quote += float(q.sum())
                volume += float(qty.sum())
                buy += float(q[~maker].sum())
                close = float(p[-1])
    assert n > 0 and buy <= quote and quote > 0 and volume > 0 and close > 0
    return dict(
        records=n,
        breaks=breaks,
        backward_ids=out_of_order,
        earlier_time=disorder,
        quote=quote,
        buy=buy,
        volume=volume,
        close=close,
    )


def one(item):
    cache = ARCH / Path(item["url"]).with_suffix(".json").name
    if cache.exists():
        r = json.loads(cache.read_text())
        if (
            all(r.get(k) == v for k, v in item.items())
            and r["parser"] == sha256(Path(__file__).read_bytes()).hexdigest()
        ):
            return r
    path = CACHE / "prints" / Path(item["url"]).name
    body = path.read_bytes() if path.exists() else get(item["url"], wait=180)
    expected = path.with_suffix(".CHECKSUM")
    remote = (
        expected.read_text()
        if expected.exists()
        else get(item["url"] + ".CHECKSUM").decode()
    )
    digest = sha256(body).hexdigest()
    assert digest == remote.split()[0], item["url"]
    rec = dict(
        **item,
        sha256=digest,
        bytes=len(body),
        verified=1,
        old_match=int(digest == item["old_digest"]),
        parser=sha256(Path(__file__).read_bytes()).hexdigest(),
        **measure(body, item["day"], item["kind"]),
    )
    cache.write_text(json.dumps(rec))
    return rec


def fetch(workers):
    ARCH.mkdir(parents=True, exist_ok=True)
    work = corrections().to_dict("records")
    print("Selected", len(work), flush=True)
    rows = []
    with ProcessPoolExecutor(workers) as pool:
        for i, row in enumerate(pool.map(one, work), 1):
            rows.append(row)
            if not i % 50 or i == len(work):
                print(
                    "Verified",
                    i,
                    sum(r["records"] for r in rows),
                    row["day"],
                    flush=True,
                )
    f = pd.DataFrame(rows)
    print(
        f.groupby(["origin", "kind"])[
            [
                "verified",
                "old_match",
                "records",
                "breaks",
                "backward_ids",
                "earlier_time",
                "bytes",
            ]
        ]
        .sum()
        .to_string()
    )
    f[
        [
            "day",
            "pair",
            "origin",
            "source",
            "kind",
            "url",
            "sha256",
            "old_digest",
            "old_match",
            "verified",
            "bytes",
        ]
    ].to_csv(SOURCE / "admission_prints.csv.gz", index=False, compression=COMP)
    f[
        [
            "day",
            "pair",
            "origin",
            "kind",
            "records",
            "breaks",
            "backward_ids",
            "earlier_time",
            "quote",
            "buy",
            "volume",
            "close",
        ]
    ].to_csv(TABLE / "admission_amounts.csv.gz", index=False, compression=COMP)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=2)
    fetch(p.parse_args().workers)
