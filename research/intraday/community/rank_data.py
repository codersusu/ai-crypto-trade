"""Collect every preselected rank-basis event's entry and retry seconds."""

from __future__ import annotations

import argparse
from datetime import timedelta
import json
import shutil
import time
import numpy as np
import pandas as pd

from rank_days import Account, groups, signal, N
from first_raw import one as raw_one
from first_data import one, compile_tool, sha, ROOT, D0, SEC
from market import csv
from public_data import CACHE, SRC

DEST = CACHE / "rank_seconds"
RAW = CACHE / "rank_prints"
DELAYS = (2, 10, 62, 122, 420)
HOLD = 14400
RETRY = 300
KEY = "event"


def candidates(a):
    mask = groups(a)["sample"]
    basis = signal("BASIS").reshape(N, 96, 36)
    day, slot, pos = np.nonzero(mask[:, None, :] & (basis != 0))
    assert len(pos) == 9146 and np.all(np.isin(pos + 1, [6, 18, 36]))
    indexes = a.ranks[day, pos]
    assert np.array_equal(a.info[indexes, 0], day)
    x = pd.DataFrame(
        dict(
            event=np.arange(len(pos)),
            symbol=a.z.symbol.to_numpy()[indexes],
            day=day,
            row=indexes,
            rank=pos + 1,
            slot=slot,
            signed=basis[day, slot, pos],
            anchor=day * SEC + slot * 900,
        )
    )
    assert (x.anchor % SEC + max(DELAYS) < SEC).all()
    assert x.symbol.str.fullmatch(r"\w{1,48}@?").all()
    return x


def targets(x):
    for symbol, g in x.groupby("symbol", sort=True):
        t = g.anchor.to_numpy()[:, None] + np.array(DELAYS)
        full = np.concatenate(
            [t.ravel(), (t[:, :, None] + HOLD + np.arange(RETRY)).ravel()]
        )
        index = np.unique(full)
        day = index // SEC
        for d in np.unique(day):
            if d < N:
                yield symbol, int(d), index[day == d] % SEC


def read(s, d, idx, *, raw=False):
    base = (RAW if raw else DEST) / f"{s}_{D0 + timedelta(days=int(d))}"
    meta = json.loads(base.with_suffix(".json").read_bytes())
    path = base.with_suffix(".npz")
    assert meta["data"] == sha(path) and meta["parser"] == sha(
        ROOT / ("first_raw.cpp" if raw else "firstscan.cpp")
    )
    with np.load(path, allow_pickle=False) as f:
        assert np.array_equal(f["idx"], idx)
        return f["x"], meta["status"]


def run(probe=False, raw=False):
    a = Account()
    x = candidates(a)
    refs = dict(zip(zip(a.z.symbol, a.z.day), a.z.index))
    tasks = list(targets(x))
    print(
        "events", len(x), "assets", x.symbol.nunique(), "files", len(tasks), flush=True
    )
    records = []
    binary = compile_tool("first_raw" if raw else "firstscan")
    code = sha(ROOT / ("first_raw.cpp" if raw else "firstscan.cpp"))
    folder = RAW if raw else DEST
    receive = raw_one if raw else one
    folder.mkdir(parents=True, exist_ok=True)
    (CACHE / "cascade_fast").mkdir(exist_ok=True, parents=True)
    for i, (s, d, idx) in enumerate(tasks, 1):
        assert shutil.disk_usage(CACHE).free > 1_400_000_000
        tick = time.monotonic()
        r, cached = receive(s, d, idx, a, refs.get((s, d)), binary, code, folder=folder)
        records.append(dict(identity=s, **r))
        if i % 10 == 0 or not cached or i == 1:
            print(
                i,
                s,
                r["date"],
                r["status"],
                r["rows"],
                r["mismatch"],
                round(time.monotonic() - tick, 1),
                flush=True,
            )
        if probe:
            return
    csv(
        pd.DataFrame(records),
        SRC / ("rank_prints.csv.gz" if raw else "rank_seconds.csv.gz"),
    )
    print(pd.DataFrame(records).status.value_counts(), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--probe", action="store_true")
    cli.add_argument("--raw", action="store_true")
    opt = cli.parse_args()
    run(opt.probe, opt.raw)
