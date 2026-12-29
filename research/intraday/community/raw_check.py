"""Independent, fixed-day comparisons of trades, aggregate prints and published klines."""

from __future__ import annotations

import json
from datetime import date
import io
import subprocess as sp
import tempfile
from pathlib import Path
import time
import shutil
import numpy as np
import pandas as pd
from quotes import CACHE, ROOT, HISTORY, ANCHORS, epoch_ms, fetch, compile_tool, sha
from bars import single
from public_data import T, SRC

RAW = CACHE / "paired"
SAMPLE = [
    (date(y, m, 15), s) for y in range(2021, 2027) for m in (3, 7, 11) for s in ANCHORS
]
EXTRA = (date(2021, 1, 12), "BTCUSDT")
COUNTS = (
    "raw raw_holes raw_reversed raw_invalid agg agg_holes agg_reversed agg_invalid "
    "unmatched empty incomplete different_group different_volume matched_raw multiple_times "
    "first_time last_time early late max_span_ms over100 cross_sec cross_min"
).split()


def process(d, s):
    key = RAW / f"{d}_{s}"
    dest = key.with_suffix(".npz")
    meta = key.with_suffix(".json")
    stamp = sha(ROOT / "match.cpp")
    if meta.exists() and dest.exists():
        info = json.loads(meta.read_text())
        if info["stamp"] == stamp and info["digest"] == sha(dest):
            return info
    inputs = []
    while shutil.disk_usage(CACHE).free < 1250000000:
        print("low disk", flush=True)
        time.sleep(120)
    with tempfile.TemporaryDirectory(dir=CACHE) as folder:
        paths = []
        for kind in ("trades", "aggTrades"):
            path = Path(folder) / kind
            path.mkdir()
            url = HISTORY + f"daily/{kind}/{s}/{s}-{kind}-{d}.zip"
            f, dg, n = fetch(url, path)
            inputs.append(
                dict(
                    day=d.isoformat(),
                    symbol=s,
                    source=kind,
                    sha256=dg,
                    bytes=n,
                    url=url,
                )
            )
            paths.append(str(f))
        exe = compile_tool("match")
        with (
            sp.Popen(["unzip", "-p", paths[0]], stdout=sp.PIPE) as r,
            sp.Popen(["unzip", "-p", paths[1]], stdout=sp.PIPE) as a,
        ):
            fd = a.stdout.fileno()
            try:
                y = sp.run(
                    [exe, str(epoch_ms(d)), str(fd)],
                    stdin=r.stdout,
                    pass_fds=(fd,),
                    capture_output=True,
                )
            finally:
                r.stdout.close()
                a.stdout.close()
            if y.returncode:
                raise ValueError(y.stderr[:220])
            assert r.wait() == a.wait() == 0
    stats = dict(zip(COUNTS, map(int, y.stderr.split()), strict=True))
    z = np.frombuffer(y.stdout, dtype="<f8").reshape(2, 86400, 9)
    with io.BytesIO() as data:
        np.savez_compressed(data, values=z)
        dest.write_bytes(data.getvalue())
    info = dict(stamp=stamp, inputs=inputs, stats=stats, digest=sha(dest))
    meta.write_text(json.dumps(info))
    return info


def group(x):
    grid = x.reshape(1440, 60, 9)
    m = np.zeros((1440, 9))
    exist = grid[:, :, 0] > 0
    idx = np.arange(len(m))
    m[:, 0] = grid[idx, exist.argmax(1), 0]
    m[:, 1] = grid[:, :, 1].max(1)
    m[:, 2] = np.where(exist, grid[:, :, 2], np.inf).min(1)
    m[:, 3] = grid[idx, 59 - exist[:, ::-1].argmax(1), 3]
    m[:, 4:] = grid[:, :, 4:].sum(1)
    m[~exist.any(1)] = 0
    return m


def diff(a, b):
    mask = (a[:, 0] > 0) & (b[:, 0] > 0)
    z = a[mask] - b[mask]
    return dict(
        pairs=int(mask.sum()),
        absent_a=int((~(a[:, 0] > 0)).sum()),
        absent_b=int((~(b[:, 0] > 0)).sum()),
        **{
            k: int((np.abs(z[:, j]) > tol).sum())
            for j, (k, tol) in enumerate(
                zip(
                    "open high low close volume quote count buy buyquote".split(),
                    [1e-7] * 5 + [1e-4, 0, 1e-7, 1e-4],
                )
            )
        },
        total_quote_bp=10000 * (np.nansum(a[:, 5]) / np.nansum(b[:, 5]) - 1),
        max_open_bp=np.max(np.abs(z[:, 0] / b[mask, 0])) * 10000,
        max_close_bp=np.max(np.abs(z[:, 3] / b[mask, 3])) * 10000,
    )


def run():
    RAW.mkdir(exist_ok=True, parents=True)
    src = []
    counts = []
    by_min = []
    by_sec = []
    for d, s in [EXTRA] + SAMPLE:
        start = time.monotonic()
        info = process(d, s)
        src.extend(info["inputs"])
        p = RAW / f"{d}_{s}.npz"
        r, a = np.load(p)["values"]
        m, _ = single("m1", s, str(d)[:7])
        m = m.reshape(-1, 1440, 9)[d.day - 1]
        tag = dict(day=d, symbol=s, outlier=int((d, s) == EXTRA))
        counts.append({**tag, **info["stats"]})
        for n, b in [("trades", r), ("agg", a)]:
            by_min.append({**tag, "source": n, **diff(group(b), m)})
        for sec in (0, 2, 10, 120):
            start_sec = np.arange(0, 86400, 15 * 60) + sec
            x, y = r[start_sec, 0], a[start_sec, 0]
            valid = (x > 0) & (y > 0)
            bp = np.abs(x[valid] / y[valid] - 1) * 1e4
            by_sec.append(
                dict(
                    **tag,
                    seconds=sec,
                    attempts=len(x),
                    both=int(valid.sum()),
                    raw_only=int(((x > 0) & (y == 0)).sum()),
                    agg_only=int(((x == 0) & (y > 0)).sum()),
                    changes=int((bp > 1e-7).sum()),
                    beyond1=int((bp > 1).sum()),
                    mean_abs=bp.mean(),
                    p95_abs=np.quantile(bp, 0.95),
                    max_abs=bp.max(),
                )
            )
        print(
            d,
            s,
            info["stats"]["raw"],
            info["stats"]["agg"],
            info["stats"]["cross_min"],
            by_min[-2]["open"],
            by_min[-1]["open"],
            round(time.monotonic() - start, 1),
            flush=True,
        )
    for folder, label, rows in [
        (SRC, "trades", src),
        (T, "raw_identity", counts),
        (T, "raw_minutes", by_min),
        (T, "raw_seconds", by_sec),
    ]:
        pd.DataFrame(rows).to_csv(
            folder / f"{label}.csv", index=False, float_format="%.11g"
        )


if __name__ == "__main__":
    run()
