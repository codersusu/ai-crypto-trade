"""Independent check on fixed event days against nonaggregated futures executions."""

from __future__ import annotations

import argparse
from datetime import date, timedelta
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
from first_data import eligible, targets, daily, SEC, COUNTS
from first_replay import evaluate
from cascade_first import SUB, D0, ORIGIN, DAY, Account
from quotes import compile_tool, fetch, runscan, HISTORY, ROOT, sha
from market import csv
from public_data import SRC, T

RAW = SUB / "raw"
STRESS = (date(2025, 10, 10) - D0).days
SIZE = SEC * 12


def sample():
    z = pd.concat([eligible(False), eligible(True)])
    return z[(z.day % np.where(z.asset.eq("alts"), 5, 10) == 0) | z.day.eq(STRESS)]


def read(data):
    assert len(data) == 8 * (SIZE + 7)
    a = np.frombuffer(data, "<f8", count=SIZE).reshape(-1, 3, 4)
    c = np.frombuffer(data, "<i8", offset=8 * SIZE)
    assert np.allclose(a[:, 0, 3], a[:, 1:, 3].sum(1))
    return a, dict(zip(COUNTS[:7], c.tolist()))


def tag(sym, d):
    return RAW / f"{sym}_{D0 + timedelta(days=int(d))}"


def one(s, d, idx, a, row, binary, code, *, folder=None):
    day = D0 + timedelta(days=d)
    sym = s.rstrip("@") + "USDT"
    base = tag(s, d) if folder is None else folder / f"{s}_{day}"
    info = base.with_suffix(".json")
    out = base.with_suffix(".npz")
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
    url = HISTORY + quote(f"daily/trades/{sym}/{sym}-trades-{day}.zip")
    dg, n, status = "", 0, "ok"
    with tempfile.TemporaryDirectory(dir=SUB) as wd:
        try:
            f, dg, n = fetch(url, Path(wd))
        except urllib.error.HTTPError as error:
            if error.code != 404:
                raise
            status = "404"
            y = np.zeros((SEC, 3, 4))
            counts = dict.fromkeys(COUNTS[:7], 0)
        else:
            y, counts = read(runscan(binary, f, [ORIGIN + DAY * d], False).stdout)
            if counts["reverse"] or counts["id_back"] or counts["dupes"]:
                status = "invalid_sequence"
    r = dict(
        date=str(day),
        symbol=sym,
        status=status,
        seconds=len(idx),
        traded=int((y[idx, 0, 0] > 0).sum()),
        **counts,
        **daily(
            y[:, 0], a.tape[row] if row is not None else np.full((1440, 4), np.nan)
        ),
        bytes=n,
        url=url,
        sha256=dg,
        parser=code,
        index=key,
    )
    np.savez_compressed(
        out, idx=idx, x=y[idx] if status == "ok" else np.zeros((len(idx), 3, 4))
    )
    r["data"] = sha(out)
    info.write_text(json.dumps(r))
    return r, False


def run(limit=None):
    a = Account()
    binary = compile_tool("first_raw")
    code = sha(ROOT / "first_raw.cpp")
    z = sample()
    print(z.groupby(["asset", z.day.eq(STRESS)]).size())
    todo = list(targets(z))
    print("days", len(todo), sum(len(i) for _, _, i in todo))
    rows = a.z[~a.z.duplicated(["symbol", "day"], keep=False)]
    look = dict(zip(zip(rows.symbol, rows.day), rows.index))
    RAW.mkdir(parents=True, exist_ok=True)
    records, failed = [], []
    for k, (s, d, idx) in enumerate(todo, 1):
        if limit and k > limit:
            return
        start = time.monotonic()
        while shutil.disk_usage(SUB).free < 1_650_000_000:
            print("waiting for disk")
            time.sleep(30)
        try:
            r, cached = one(s, d, idx, a, look.get((s, d)), binary, code)
        except Exception as e:
            print("error", s, d, repr(e), flush=True)
            failed.append((s, d))
            if len(failed) >= 5:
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
    csv(df, SRC / "first_raw.csv.gz")
    print(df.status.value_counts())


def evaluate_raw(a, z):
    results = []
    for s, g in z.groupby("symbol"):
        times, values = [], []
        for code, d, idx in targets(g):
            assert s == code
            info = json.loads(tag(s, d).with_suffix(".json").read_text())
            f = tag(s, d).with_suffix(".npz")
            assert info["data"] == sha(f)
            with np.load(f) as x:
                assert np.array_equal(idx, x["idx"])
                times.append(idx + d * SEC)
                values.append(x["x"])
        t = np.concatenate(times)
        p = np.concatenate(values)
        for label, directional in [("trades", False), ("same_aggressor", True)]:
            v = evaluate(
                a, g, t, p if directional else p[:, 0], same_aggressor=directional
            )
            results.append(pd.DataFrame(v).assign(method=label))
    return pd.concat(results, ignore_index=True)


def report():
    z = sample()
    raw = evaluate_raw(Account(), z)
    agg = pd.concat(
        [pd.read_parquet(SUB / f"results_{s}.parquet") for s in ("alt", "major")],
        ignore_index=True,
    )
    agg = agg[agg.event.isin(z.event)]
    groups = ["asset", "hold", "lag", "stress_date"]
    agg = agg.assign(stress_date=agg.day.eq(STRESS))
    raw = raw.assign(stress_date=raw.day.eq(STRESS))
    rows = []
    for keys, b in raw.groupby(groups + ["method"]):
        k = agg[
            (agg.asset == keys[0])
            & (agg.hold == keys[1])
            & (agg.lag == keys[2])
            & (agg.stress_date == keys[3])
        ]
        x = k.merge(
            b,
            how="outer",
            on=["event", "day", "side"],
            validate="1:1",
            suffixes=("_a", "_b"),
        )
        assert x.status_a.notna().all() and x.status_b.notna().all()
        left = x.status_a.eq("roundtrip")
        right = x.status_b.eq("roundtrip")
        m = x[left & right]
        saving = m.side * (m.px_a - m.px_b) / m.px_a * 1e4
        dn = m.net_b - m.net_a
        rows.append(
            dict(
                **dict(zip(groups + ["method"], keys)),
                signals=len(x),
                days=x.day.nunique(),
                complete_agg=left.sum(),
                complete_raw=right.sum(),
                only_agg=(left & ~right).sum(),
                only_raw=(right & ~left).sum(),
                both=len(m),
                incomplete_a=(x.entered_a & ~left).sum(),
                incomplete_b=(x.entered_b & ~right).sum(),
                all_agg=x.net_a.mean(),
                all_raw=x.net_b.mean(),
                mean_agg=m.net_a.mean(),
                mean_raw=m.net_b.mean(),
                diff=dn.mean(),
                abs_diff=dn.abs().mean(),
                entry_saved=saving.mean(),
                entry_abs=saving.abs().mean(),
                changed=(saving.abs() > 1e-6).sum(),
                over1=(saving.abs() > 1.0).sum(),
                q95=saving.abs().quantile(0.95),
                maximum=saving.abs().max(),
            )
        )
    csv(pd.DataFrame(rows), T / "first_raw.csv")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("operation", choices=["data", "report"])
    cli.add_argument("--probe", type=int)
    args = cli.parse_args()
    if args.operation == "data":
        run(args.probe)
    else:
        report()
