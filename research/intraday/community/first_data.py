"""Temporary second bars around forced selling/buying, with source checks."""

from __future__ import annotations

import argparse
from datetime import timedelta
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import time
import urllib.error
from urllib.parse import quote

import numpy as np
import pandas as pd

from quotes import compile_tool, fetch, runscan, HISTORY, ROOT, sha
import tape
from cascade_first import SUB, RETRY, EXITS, D0, ORIGIN, DAY, arrivals, Account
from market import csv
from public_data import SRC

COUNTS = "rows pre post gaps dupes reverse id_back trade_gaps".split()
SEC = 86400
NROWS = 4 * SEC
DEST = SUB / "days"


def eligible(majors):
    x = pd.read_parquet(SUB / "events.parquet")
    return x[x.reason.eq("scheduled") & x.asset.eq("alts").ne(majors)]


def targets(x):
    for sym, g in x.groupby("symbol", sort=True):
        t = np.concatenate([s.values for s in arrivals(g).values()])
        index = np.unique(
            np.concatenate(
                [t] + [(t[:, None] + h * 60 + np.arange(RETRY)).ravel() for h in EXITS]
            )
        )
        day = index // SEC
        days, lo = np.unique(day, return_index=True)
        for d, a, b in zip(days, lo, np.r_[lo[1:], len(day)]):
            yield sym, int(d), (index[a:b] - d * SEC).astype("<i4")


def unpack(out):
    assert len(out) == 8 * (NROWS + len(COUNTS))
    y = np.frombuffer(out, dtype="<f8", count=NROWS).reshape(SEC, 4)
    q = np.frombuffer(out, dtype="<i8", offset=NROWS * 8)
    return y, dict(zip(COUNTS, q.tolist()))


def daily(y, data):
    raw = y[:, 3].reshape(1440, 60).sum(axis=1)
    ref = data[:, 1].astype(float) * data[:, 3]
    valid = np.isfinite(ref) & (ref >= 0)
    # The upstream panel may lack out-of-universe minutes. Do not invent a turnover.
    diff = raw[valid] - ref[valid]
    return dict(
        volume=float(raw.sum()),
        volume_matched=float(raw[valid].sum()),
        basis=float(ref[valid].sum()),
        checked=int(valid.sum()),
        empty=int((raw <= 0).sum()),
        empty_ref=int((ref[valid] == 0).sum()),
        mismatch=int((np.abs(diff) > 1 + 1e-5 * ref[valid]).sum()),
        abs_usd=float(np.abs(diff).sum()),
    )


def tag(s, d):
    return DEST / f"{s}_{D0 + timedelta(days=d)}"


def one(s, d, idx, a, row, binary, code, *, folder=None):
    date = D0 + timedelta(days=d)
    # Only the exchange URL drops the old-listing marker. Cache paths retain it.
    sym = s.rstrip("@") + "USDT"
    fp = tag(s, d) if folder is None else folder / f"{s}_{date}"
    info, out = fp.with_suffix(".json"), fp.with_suffix(".npz")
    key = hashlib.sha256(idx.tobytes()).hexdigest()
    if info.exists() and out.exists():
        r = json.loads(info.read_text())
        if (
            r["parser"] == code
            and r["index"] == key
            and r["data"] == sha(out)
            and r["status"] == "ok"
        ):
            return r, True
    url = HISTORY + quote(f"daily/aggTrades/{sym}/{sym}-aggTrades-{date}.zip")
    dg, n, status = "", 0, "ok"
    with tempfile.TemporaryDirectory(dir=SUB) as wd:
        try:
            f, dg, n = fetch(url, Path(wd))
        except urllib.error.HTTPError as error:
            if error.code != 404:
                raise
            status = "404"
            y = np.zeros((SEC, 4))
            counts = dict.fromkeys(COUNTS, 0)
        else:
            y, counts = unpack(runscan(binary, f, [ORIGIN + DAY * d], False).stdout)
            if counts["reverse"] or counts["id_back"] or counts["dupes"]:
                status = "invalid_sequence"
    r = dict(
        date=str(date),
        symbol=sym,
        status=status,
        seconds=len(idx),
        traded=int((y[idx, 0] > 0).sum()),
        **counts,
        **daily(y, a.tape[row] if row is not None else np.full((1440, 4), np.nan)),
        bytes=n,
        url=url,
        sha256=dg,
        parser=code,
        index=key,
    )
    # Non-monotone source: retain audit row and report unavailable, not a cheap fill.
    np.savez_compressed(
        out, idx=idx, x=y[idx] if status == "ok" else np.zeros((len(idx), 4))
    )
    r["data"] = sha(out)
    info.write_text(json.dumps(r))
    return r, False


def run(limit=None, retry=False):
    a = Account()
    binary = compile_tool("firstscan")
    code = sha(ROOT / "firstscan.cpp")
    todo = list(targets(eligible(False)))
    print("alt days", len(todo), sum(len(i) for _, _, i in todo))
    rows = a.z[~a.z.duplicated(["symbol", "day"], keep=False)]
    look = dict(zip(zip(rows.symbol, rows.day), rows.index))
    DEST.mkdir(parents=True, exist_ok=True)
    records, failed = [], []
    for k, (s, d, idx) in enumerate(todo, 1):
        if limit and k > limit:
            return
        start = time.monotonic()
        while shutil.disk_usage(SUB).free < 1_300_000_000:
            print("waiting for disk")
            time.sleep(20)
        try:
            r, cached = one(s, d, idx, a, look.get((s, d)), binary, code)
        except Exception as e:
            print("error", s, d, repr(e), flush=True)
            failed.append((s, d))
            if len(failed) >= (20 if retry else 5):
                raise
            continue
        records.append(r)
        if not cached or k % 100 == 0:
            print(
                k,
                r["date"],
                s,
                r["status"],
                r["rows"],
                r["mismatch"],
                round(time.monotonic() - start, 1),
                flush=True,
            )
    if failed:
        raise ValueError(failed)
    df = pd.DataFrame(records)
    csv(df, SRC / "first_days.csv.gz")
    print(df.status.value_counts())


def prices(x):
    """For majors use the identical archived tape and integer USD volume as the main study."""
    for sym, g in x.groupby("symbol", sort=True):
        secs, px = [], []
        last = None
        for s, d, idx in targets(g):
            assert s == sym
            if g.asset.iloc[0] == "alts":
                base = tag(s, d)
                assert json.loads(base.with_suffix(".json").read_text())["data"] == sha(
                    base.with_suffix(".npz")
                )
                with np.load(base.with_suffix(".npz")) as f:
                    assert np.array_equal(f["idx"], idx)
                    view = f["x"]
            else:
                date = D0 + timedelta(days=d)
                first = date.replace(day=1)
                if first != last:
                    market, m = s + "USDT", str(date)[:7]
                    path = tape.stem(market, m)
                    assert (
                        sha(path.with_suffix(".zst"))
                        == json.loads(path.with_suffix(".json").read_text())["sec"]
                    )
                    a = tape.load(market, m)
                    last = first
                view = a[(date.day - 1) * SEC + idx][:, [0, 1, 2, 4]].astype("f8")
                view[:, :3] /= 1e4
            secs.append(idx.astype("i8") + d * SEC)
            px.append(view)
        yield g, np.concatenate(secs), np.vstack(px)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--probe", type=int)
    cli.add_argument("--retry", action="store_true")
    args = cli.parse_args()
    run(args.probe, args.retry)
