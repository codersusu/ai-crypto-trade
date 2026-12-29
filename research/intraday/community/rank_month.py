"""Locate large raw/aggregate discrepancies against independently packaged files."""

from __future__ import annotations

import argparse
from datetime import date
import io
import json
from pathlib import Path
import shutil
import tempfile
from urllib.parse import quote
from urllib.request import Request, urlopen
from zipfile import ZipFile
import numpy as np
import pandas as pd

from first_data import unpack
from first_raw import read as raw_read
from rank_data import Account, candidates, DEST, RAW, DELAYS, HOLD, SEC
from quotes import D0, ROOT, HISTORY, sha, epoch_ms, runscan, compile_tool, fetch
from public_data import CACHE, SRC, T
from market import csv

BASE = CACHE / "rank_month"
LIMIT = 1_000_000_000


def kline(path, day):
    with ZipFile(path) as z:
        assert len(z.infolist()) == 1
        data = z.read(z.infolist()[0])
    x = pd.read_csv(io.BytesIO(data), header=None, skiprows=int(not data[:1].isdigit()))
    assert x.shape == (1440, 12)
    start = epoch_ms(day) + np.arange(1440) * 60000
    assert np.array_equal(x[0], start) and np.array_equal(x[6], start + 59999)
    return x[[1, 4, 5, 7, 8]].to_numpy(dtype=float), {"rows": len(x)}


def location(s, d, scope, kind):
    symbol = s.rstrip("@") + "USDT"
    stamp = d.isoformat()[:7] if scope == "monthly" else d.isoformat()
    interval = "1m/" if kind == "klines" else ""
    label = "1m" if interval else kind
    fn = f"{symbol}-{label}-{stamp}.zip"
    return HISTORY + quote(f"{scope}/{kind}/{symbol}/{interval}{fn}")


def load(s, d, scope, kind):
    url = location(s, d, scope, kind)
    key = BASE / f"{s}_{d}_{scope}_{kind}"
    fp, cache = key.with_suffix(".json"), key.with_suffix(".npz")
    target = "first_raw" if kind == "trades" else "firstscan"
    parser = sha(ROOT / (target + ".cpp")) if kind != "klines" else sha(Path(__file__))
    if fp.is_file() and cache.is_file():
        rec = json.loads(fp.read_bytes())
        if rec["data"] == sha(cache) and rec["parser"] == parser and rec["url"] == url:
            with np.load(cache, allow_pickle=False) as g:
                return g["x"], rec
    base = dict(identity=s, date=str(d), scope=scope, kind=kind, url=url, parser=parser)
    if scope == "monthly":
        with urlopen(Request(url, method="HEAD"), timeout=45) as r:
            estimate = int(r.headers.get("Content-Length", "0"))
        if estimate > LIMIT or not estimate:
            return None, dict(base, bytes=estimate, status="size")
    assert shutil.disk_usage(CACHE).free > LIMIT + 1_100_000_000
    with tempfile.TemporaryDirectory(dir=BASE) as folder:
        f, dg, n = fetch(url, Path(folder))
        if scope == "monthly":
            assert n == estimate
        if kind == "klines":
            y, counts = kline(f, d)
        else:
            binary = compile_tool(target)
            b = runscan(binary, f, [epoch_ms(d)], False)
            if kind == "trades":
                y, counts = raw_read(b.stdout)
                y = y[:, 0]
            else:
                y, counts = unpack(b.stdout)
            assert counts["dupes"] == counts["reverse"] == counts["id_back"] == 0
    np.savez_compressed(cache, x=y)
    rec = dict(base, **counts, sha256=dg, bytes=n, status="ok", data=sha(cache))
    fp.write_text(json.dumps(rec))
    print(s, d, kind, scope, n, flush=True)
    return y, rec


def diagnose(a, x, s, d, aggregate):
    docs = []

    def get(scope, kind):
        values, receipt = load(s, d, scope, kind)
        docs.append(receipt)
        return values

    kl = get("daily", "klines")
    raw = get("daily", "trades")
    agg = get("daily", "aggTrades")
    alt = get("monthly", "aggTrades" if aggregate else "trades")
    # Verify both new daily archives are byte-identical to the original experiment.
    for rec, label in zip(docs[1:3], ["rank_prints", "rank_seconds"]):
        old = json.loads((CACHE / label / f"{s}_{d}.json").read_bytes())
        assert old["sha256"] == rec["sha256"]
    day = (d - D0).days
    row = a.z[(a.z.symbol == s) & (a.z.day == day)].index.item()
    v = a.tape[row]
    ref = v[:, 1] * v[:, 3]
    valid = np.isfinite(ref) & (ref >= 0)
    prior = kl[:, 3]
    timed = prior > 0
    data = pd.DataFrame(
        dict(identity=s, date=str(d), minute=np.arange(1440), panel=ref, daily=prior)
    )
    exposures = x[x.symbol == s]
    times = exposures.anchor.to_numpy()[:, None] + np.array(DELAYS)
    refs = np.unique(np.r_[times.ravel(), times.ravel() + HOLD])
    secs = refs[refs // SEC == day] % SEC
    data["clocks"] = np.bincount(secs // 60, minlength=1440)
    summary = dict(
        identity=s,
        date=str(d),
        day=day,
        checked=int(valid.sum()),
        panel=ref[valid].sum(),
        daily=prior.sum(),
        compared=prior[valid].sum(),
        panel_delta=np.abs(ref[valid] - prior[valid]).sum(),
        clocks=len(secs),
    )
    for label, q in (("aggregate", agg), ("raw", raw), ("monthly", alt)):
        if q is None:
            continue
        amount = q[:, 3].reshape(-1, 60).sum(1)
        diff = amount - prior
        test = 1 + 1e-5 * prior
        gap = np.flatnonzero(abs(diff) > test)
        data[label] = amount
        k = np.argmin(diff)
        audit = {
            "volume": amount.sum(),
            "difference": diff.sum(),
            "abs": abs(diff).sum(),
            "mismatch": len(gap),
            "first": gap[0] if len(gap) else -1,
            "worst": k,
            "largest_shortfall": -diff[k],
            "missing_minutes": ((amount == 0) & timed).sum(),
            "available": (q[secs, 0] > 0).sum(),
            "disputed_clocks": np.isin(secs // 60, gap).sum(),
            "different_from_daily_agg": np.any(q != agg, axis=1).sum(),
            "different_target_from_agg": np.any(q[secs] != agg[secs], axis=1).sum(),
            "different_from_daily_raw": np.any(q != raw, axis=1).sum(),
            "different_target_from_raw": np.any(q[secs] != raw[secs], axis=1).sum(),
        }
        summary.update({label + "_" + k: v for k, v in audit.items()})
    return docs, summary, data


def run(pilot, aggregate=False):
    BASE.mkdir(parents=True, exist_ok=True)
    inventory = []
    folder = DEST if aggregate else RAW
    for f in folder.glob("*.json"):
        r = json.loads(f.read_bytes())
        if r["basis"] > 0 and r["abs_usd"] > 0.01 * r["basis"]:
            inventory.append((f.stem.rsplit("_", 1)[0], date.fromisoformat(r["date"])))
    inventory.sort()
    if not pilot:
        ref = pd.read_csv(
            SRC / ("rank_seconds.csv.gz" if aggregate else "rank_prints.csv.gz"),
            keep_default_na=False,
        )
        idx = ref[ref.abs_usd > 0.01 * ref.basis]
        assert inventory == sorted(
            (r.identity, date.fromisoformat(r.date))
            for r in idx.itertuples()
            if r.basis > 0
        )
    a = Account()
    x = candidates(a)
    refs, summary, detail = [], [], []
    for s, d in inventory[:6]:
        docs, b, frame = diagnose(a, x, s, d, aggregate)
        refs.extend(docs)
        summary.append(b)
        detail.append(frame)
    print("disputes", len(inventory), "inspected", len(summary), flush=True)
    if pilot:
        return
    label = "rank_agg_month" if aggregate else "rank_month"
    csv(pd.DataFrame(refs), SRC / f"{label}.csv")
    csv(pd.DataFrame(summary), T / f"{label}.csv")
    csv(pd.concat(detail), T / f"{label}_detail.csv.gz")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--pilot", action="store_true")
    cli.add_argument("--aggregate", action="store_true")
    args = cli.parse_args()
    run(args.pilot, args.aggregate)
