"""Versioned open datasets only. No account endpoints, identifiers or raw fills in output."""

from __future__ import annotations

from datetime import date
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import time
import urllib.request
import urllib.error
import lz4.frame
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from public_data import CACHE, SRC, T, cal, epoch_ms
from market import csv

OUT = CACHE / "public_fills"
COINS = ("BTC", "ETH")
JAN = date(2026, 1, 1)
END = date(2026, 8, 1)
MONTHS = tuple(d for d in cal(JAN, END) if d.day == 1)
INDEX = SRC / "public_fills.csv.gz"
FUND = T / "public_funding.csv.gz"
VERSIONS = {
    "hour": (
        "ironflow/hyperliquid-open-interest",
        "062e78c347b472605d454c95c1b46ef48ef01a2b",
        "data",
    ),
    "fills": (
        "Hydromancer/hyperliquid-reservoir",
        "07a48ec02af27c28c2927c880fed2dde40cf29c9",
        "fills_perp/hyperliquid",
    ),
    "value": (
        "Hydromancer/hyperliquid-reservoir",
        "07a48ec02af27c28c2927c880fed2dde40cf29c9",
        "snapshots",
    ),
    "ctx": (
        "ProbioticFarmer/hyperliquid-augmented-copytrading",
        "064bc5ea76a6f0db8dd5c2b66f598e925857784d",
        "asset_ctxs",
    ),
    "fund": (
        "ironflow/hyperliquid-funding",
        "a3895200ebb85eeff92b1ffa8a00d9376844daae",
        "data",
    ),
}


def filename(k, d):
    return {
        "fills": f"fills_perp_hyperliquid_{d}.parquet",
        "value": f"account_values_{d}.parquet",
        "hour": d.strftime("%Y-%m.parquet"),
        "fund": d.strftime("%Y-%m.parquet"),
        "ctx": d.strftime("%Y%m%d.csv.lz4"),
    }[k]


def listing(kind):
    dataset, version, part = VERSIONS[kind]
    prefix = (
        "https://huggingface.co/api/datasets/"
        + dataset
        + "/tree/"
        + version
        + "/"
        + part
    )
    url = prefix + "?limit=1000"
    out = {}
    while url:
        if not url.startswith(prefix):
            raise ValueError("unexpected archive link")
        with urllib.request.urlopen(url, timeout=60) as f:
            a = json.load(f)
            url = f.headers.get("Link", "").split(";")[0].strip("<>")
        out.update((r["path"], r) for r in a)
    return out


def manifest():
    rows = []
    for kind, (dataset, version, part) in VERSIONS.items():
        data = listing(kind)
        end = END + date.resolution if kind == "ctx" else END
        for d in cal(JAN, end):
            if kind == "ctx" and d == date(2026, 7, 8):
                continue
            if kind in ("value", "fund", "hour") and d.day != 1:
                continue
            path = part + "/" + filename(kind, d)
            r = data[path]
            url = (
                "https://huggingface.co/datasets/"
                + dataset
                + "/resolve/"
                + version
                + "/"
                + path
            )
            assert r["lfs"]["size"] == r["size"]
            rows.append(
                dict(kind=kind, day=d, bytes=r["size"], sha256=r["lfs"]["oid"], url=url)
            )
    csv(pd.DataFrame(rows), INDEX)


def records():
    g = pd.read_csv(INDEX)
    assert not g.duplicated(["kind", "day"]).any()
    return {(r.kind, date.fromisoformat(r.day)): r for r in g.itertuples()}


def retrieve(item, path):
    """Check publisher LFS SHA-256, store the raw file only inside a temporary directory."""
    if shutil.disk_usage(OUT).free < 1_100_000_000 + item.bytes:
        raise RuntimeError("disk reserve")
    for n in range(5):
        h = hashlib.sha256()
        try:
            with (
                urllib.request.urlopen(item.url, timeout=180) as f,
                path.open("wb") as target,
            ):
                while block := f.read(1024 * 1024):
                    target.write(block)
                    h.update(block)
            if path.stat().st_size != item.bytes or h.hexdigest() != item.sha256:
                raise ValueError("incomplete or changed source")
            return
        except urllib.error.HTTPError as ex:
            if ex.code in (403, 404, 451):
                raise
            if ex.code == 429:
                raise RuntimeError("public limit reached") from ex
        except (OSError, ValueError):
            if n == 4:
                raise
        time.sleep(2 ** (n + 1))
    raise RuntimeError(item.url)


def tokenise(x):
    """Stable anonymous join only. Never publish join columns, even hashed."""
    return np.fromiter(
        (hashlib.blake2b(v.lower().encode(), digest_size=16).digest() for v in x),
        dtype="S16",
        count=len(x),
    )


def save_accounts(path, d):
    t = pq.read_table(
        path,
        columns=["user", "dex", "account_value", "account_mode", "collateral_token"],
        use_threads=False,
    )
    col = t["dex"]
    t = t.filter(pc.equal(col, "hyperliquid"))
    assert len(t) > 0
    key = tokenise(t["user"].to_pylist())
    assert len(key) == len(np.unique(key))
    v = t["account_value"].cast(pa.float64()).to_numpy()
    assert np.isfinite(v).all()
    np.savez_compressed(OUT / f"equity_{d}.npz", key=key, equity=v)
    return len(key)


def contexts(path):
    with lz4.frame.open(path, "rb") as f:
        m = pd.read_csv(f, usecols=["time", "coin", "oracle_px", "mark_px", "funding"])
    y = m[m.coin.isin(COINS)].copy()
    y["ms"] = (
        pd.to_datetime(y.time, utc=True, format="mixed")
        .astype("datetime64[ns, UTC]")
        .astype("i8")
        // 1000000
    )
    return y.drop(columns="time").reset_index(drop=True)


def fundrates(path):
    names = ["timestamp", "coin", "funding_rate", "dex"]
    t = pq.read_table(path, columns=names, use_threads=False).to_pandas()
    t = t.loc[t.coin.isin(COINS) & t.dex.eq("")].copy()
    t["ms"] = (
        pd.to_datetime(t.timestamp, utc=True).astype("datetime64[ns, UTC]").astype("i8")
        // 1000000
    )
    return t[["ms", "coin", "funding_rate"]].reset_index(drop=True)


def hourly(path):
    t = pq.read_table(
        path,
        columns=["timestamp", "coin", "dex", "oracle_price", "mark_price"],
        use_threads=False,
    ).to_pandas()
    t = t.loc[t.coin.isin(COINS) & t.dex.eq("")].copy()
    # The timestamp labels the hour's START and the observation is the LAST reading.
    t["ms"] = (
        pd.to_datetime(t.timestamp, utc=True).astype("datetime64[ns, UTC]").astype("i8")
        // 1000000
        + 3540000
    )
    return (
        t[["ms", "coin", "oracle_price", "mark_price"]]
        .rename(columns={"oracle_price": "oracle_px", "mark_price": "mark_px"})
        .reset_index(drop=True)
    )


def funding(stop=END):
    total = (stop - JAN).days * 24
    data = {}
    for k in ("ctx", "fund", "hour"):
        data[k] = pd.concat(
            [pd.read_parquet(f) for f in sorted(OUT.glob(k + "_*.parquet"))]
        )
        assert not data[k].duplicated(["coin", "ms"]).any()
    out = []
    for c in COINS:
        x = data["ctx"].query("coin==@c").sort_values("ms")
        r = data["fund"].query("coin==@c").sort_values("ms")
        x = x[x.ms <= epoch_ms(stop)].copy()
        h = data["hour"].query("coin==@c").sort_values("ms")
        h = h[(h.ms <= epoch_ms(stop)) & h.oracle_px.gt(0) & h.mark_px.gt(0)].copy()
        r = r[r.ms < epoch_ms(stop)]
        x["fallback"] = False
        h["fallback"] = True
        x = pd.concat([x, h]).drop_duplicates("ms", keep="first").sort_values("ms")
        stamp = x.ms.to_numpy("i8")
        ats = r.ms.to_numpy("i8")
        planned = epoch_ms(JAN) + np.arange(total) * 3600000
        assert np.all((ats - planned >= 0) & (ats - planned < 60000)), c
        targets = np.r_[ats, epoch_ms(stop)]
        i = np.clip(np.searchsorted(stamp, targets, "right") - 1, 0, len(stamp) - 1)
        j = np.minimum(i + 1, len(stamp) - 1)
        choose = np.where(
            np.abs(targets - stamp[i]) <= np.abs(stamp[j] - targets), i, j
        )
        age = targets - stamp[choose]
        assert np.max(np.abs(age)) <= 600_000, (c, np.max(np.abs(age)))
        mark = x.mark_px.to_numpy(float)
        oracle = x.oracle_px.to_numpy(float)
        assert np.all(
            np.isfinite(mark) & (mark > 0) & np.isfinite(oracle) & (oracle > 0)
        )
        rate = np.r_[r.funding_rate, 0.0]
        out.append(
            pd.DataFrame(
                dict(
                    asset=c,
                    ms=targets,
                    age_ms=age,
                    hourly=x.fallback.to_numpy()[choose],
                    rate=rate,
                    oracle=oracle[choose],
                    mark=mark[choose],
                    end_anchor=np.arange(len(rate)) == total,
                    oracle_delta=np.maximum(
                        np.abs(oracle[choose] - oracle[np.maximum(choose - 1, 0)]),
                        np.abs(
                            oracle[choose]
                            - oracle[np.minimum(choose + 1, len(oracle) - 1)]
                        ),
                    ),
                )
            )
        )
    result = pd.concat(out, ignore_index=True)
    if stop == END:
        csv(result, FUND)
    return result


def build(limit=None):
    OUT.mkdir(exist_ok=True, parents=True)
    links = records()
    logs = []
    for k in ("fund", "hour", "value", "ctx"):
        for (kind, d), item in links.items():
            if k != kind or (limit and d >= limit):
                continue
            record = OUT / f"{k}_{d}.json"
            target = OUT / (f"equity_{d}.npz" if k == "value" else f"{k}_{d}.parquet")
            if target.exists() and record.exists():
                logs.append(json.loads(record.read_text()))
                continue
            with tempfile.TemporaryDirectory(dir=OUT) as tmp:
                path = Path(tmp) / "source"
                retrieve(item, path)
                if k == "value":
                    n = save_accounts(path, d)
                else:
                    y = {"ctx": contexts, "fund": fundrates, "hour": hourly}[k](path)
                    n = len(y)
                    y.to_parquet(target, index=False)
            summary = dict(kind=k, day=str(d), rows=n, sha256=item.sha256)
            record.write_text(json.dumps(summary))
            logs.append(summary)
            print(k, d, n, flush=True)
    if not limit:
        funding()
        csv(pd.DataFrame(logs), SRC / "public_contexts.csv")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", action="store_true")
    p.add_argument("--stop", type=date.fromisoformat)
    args = p.parse_args()
    if args.manifest or not INDEX.exists():
        manifest()
    build(args.stop)
