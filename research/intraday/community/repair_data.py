"""Independent daily data on predefined abnormal archive days. No strategy inputs."""

from __future__ import annotations

from datetime import date, timedelta
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import shutil
import subprocess as sp
import tempfile
import urllib.error
import numpy as np
import pandas as pd
from public_data import SRC, T, ANCHORS, D0, D1, monthdays
from quotes import CACHE, ROOT, HISTORY, epoch_ms, fetch, runscan, compile_tool, sha
from market import csv
import bars
import tape

STAGE = CACHE / "repairs"
FILES = ("trades", "aggTrades")
TOL = np.array([1e-7] * 5 + [1e-4, 0, 1e-7, 1e-4])


def conflicts(b, z):
    return dict(
        missing=(b[:, 4] > 0) & (z[:, 4] == 0),
        conflict=z[:, 13] > 0,
        discontinuity=z[:, 12] > 0,
        close_gt1=(b[:, 4] > 0)
        & (z[:, 4] > 0)
        & (abs(b[:, 3] - z[:, 3]) * 10000 > b[:, 3]),
    )


def discovery(sym):
    """Use only the original monthly source and the official published minutes."""
    selected = {}
    after = set()
    prev = None
    for tag in monthdays(D0, D1):
        p = tape.stem(sym, tag)
        archives = json.loads(p.with_suffix(".json").read_text())
        assert archives["minute"] == sha(p.with_suffix(".npz"))
        start = date.fromisoformat(tag + "-01")
        if prev is not None and archives["raw"][0]["a0"] != prev + 1:
            after.update([start - timedelta(days=1), start])
        prev = archives["raw"][-1]["a1"]
        b, _ = bars.single("m1", sym, tag)
        with np.load(p.with_suffix(".npz")) as f:
            z = f["minute"]
        assert len(b) == len(z)
        issues = conflicts(b, z)
        flags = np.logical_or.reduce(list(issues.values()))
        for i in np.flatnonzero(flags.reshape(-1, 1440).any(1)):
            day = start + timedelta(days=int(i))
            x = slice(int(i) * 1440, (int(i) + 1) * 1440)
            selected[day] = {k: int(v[x].sum()) for k, v in issues.items()}
    for a in after:
        selected.setdefault(a, dict.fromkeys(issues, 0))
    return [
        (s, dict(**selected[s], boundary=int(s in after))) for s in sorted(selected)
    ]


@lru_cache(maxsize=1)
def scanner():
    """Adapt only the schema. Each raw record spans a single trade ID."""
    s = (ROOT / "tapescan.cpp").read_text()
    for before, after in [
        (
            '(!std::strncmp(line, "agg_trade_id,", 13)',
            '(!std::strncmp(line, "id,", 3) || !std::strncmp(line, "agg_trade_id,", 13)',
        ),
        (
            "I first = field<I>(p, end), last = field<I>(p, end), ts = field<I>(p, end);",
            "(void)field<double>(p, end); I first = a, last = a, ts = field<I>(p, end);",
        ),
    ]:
        assert s.count(before) == 1
        s = s.replace(before, after)
    key = hashlib.sha256(s.encode()).hexdigest()
    exe = STAGE / ("raw_" + key[:16])
    if not exe.exists():
        sp.run(
            [
                "g++",
                "-x",
                "c++",
                "-std=c++17",
                "-O3",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-o",
                str(exe),
                "-",
            ],
            input=s.encode(),
            check=True,
        )
    return exe, key


def stem(sym, day, kind):
    return STAGE / f"{sym}_{day}_{kind}"


def acquire(sym, day, kind):
    assert kind in FILES
    name = stem(sym, day, kind)
    detail, save = name.with_suffix(".json"), name.with_suffix(".npz")
    binary, parser = (
        scanner()
        if kind == "trades"
        else (compile_tool("tapescan"), sha(ROOT / "tapescan.cpp"))
    )
    if detail.is_file():
        out = json.loads(detail.read_text())
        assert out["parser"] == parser
        if out["status"] == "ok":
            assert save.exists() and sha(save) == out["digest"]
        return out
    url = HISTORY + f"daily/{kind}/{sym}/{sym}-{kind}-{day}.zip"
    out = dict(symbol=sym, day=str(day), kind=kind, url=url, parser=parser)
    assert shutil.disk_usage(CACHE).free > 1_050_000_000
    with tempfile.TemporaryDirectory(dir=CACHE) as td:
        try:
            src, h, size = fetch(url, Path(td), timeout=200)
        except urllib.error.HTTPError as e:
            if e.code != 404:
                raise
            out.update(status="404")
        else:
            out.update(sha256=h, bytes=size)
            try:
                scan = runscan(binary, src, [epoch_ms(day), 1], False)
            except ValueError as e:
                if "bad trade record: empty" not in str(e):
                    raise
                out.update(status="empty")
            else:
                meta = dict(zip(tape.KEYS, map(int, scan.stderr.split()), strict=True))
                a = np.frombuffer(scan.stdout, "<i4", count=86400 * 5).reshape(-1, 5)
                z = np.frombuffer(
                    scan.stdout, "<f8", count=1440 * 14, offset=a.nbytes
                ).reshape(-1, 14)
                y = np.frombuffer(scan.stdout, "<f8", offset=a.nbytes + z.nbytes)
                assert a.shape == (86400, 5) and y.shape == (100,)
                assert np.isclose(z[:, 4].sum(), y.sum(), atol=1e-6, rtol=1e-9)
                np.savez_compressed(save, sec=a, minute=z, histogram=y)
                out.update(status="ok", **meta, digest=sha(save))
    detail.write_text(json.dumps(out))
    return out


def evaluate(b, z, meta):
    valid = np.isfinite(b).all(1)
    active = valid & (b[:, 4] > 0)
    missing = int((valid & ((b[:, 4] > 0) != (z[:, 4] > 0))).sum())
    common = active & (z[:, 4] > 0)
    gap = (abs(z[common, :9] - b[common]) > TOL).any(1)
    max_close = float(np.max(abs(z[common, 3] / b[common, 3] - 1) * 10000, initial=0))
    regular = all(
        meta[k] == 0
        for k in [
            "invalid",
            "pre",
            "post",
            "aggregate_gaps",
            "reverse",
            "duplicates",
            "reverse_id",
        ]
    )
    passed = bool(
        regular
        and not missing
        and common.any()
        and (not gap.any() if meta["kind"] == "trades" else max_close <= 1)
    )
    return dict(
        regular=int(regular),
        eligible=int(passed),
        valid=int(valid.sum()),
        unmatched=missing,
        mismatch=int(gap.sum()),
        close_bp=max_close,
        active=int(common.sum()),
    )


def collect():
    STAGE.mkdir(exist_ok=True, parents=True)
    sources = []
    report = []
    for sym in ANCHORS:
        a = discovery(sym)
        print(sym, len(a), "selected", flush=True)
        for day, reasons in a:
            b, _ = bars.single("m1", sym, str(day)[:7])
            start = (day.day - 1) * 1440
            diag = {"symbol": sym, "day": day, **reasons}
            current = "original"
            for kind in FILES:
                rec = acquire(sym, day, kind)
                sources.append(rec)
                if rec["status"] == "ok":
                    with np.load(stem(sym, day, kind).with_suffix(".npz")) as f:
                        check = evaluate(b[start : start + 1440], f["minute"], rec)
                    if current == "original" and check["eligible"]:
                        current = kind
                else:
                    check = {"eligible": 0}
                diag.update({kind + "_" + k: v for k, v in check.items()})
                print(
                    sym,
                    day,
                    kind,
                    rec["status"],
                    check["eligible"],
                    rec.get("rows", 0),
                    flush=True,
                )
            report.append(dict(**diag, chosen=current))
    csv(pd.DataFrame(sources), SRC / "repair_archives.csv.gz")
    csv(pd.DataFrame(report), T / "repair_days.csv")


if __name__ == "__main__":
    collect()
