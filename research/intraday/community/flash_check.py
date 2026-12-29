"""Was an October 10 shortfall specific to daily or to raw archives?

AAVE was seen first. ADA is the next alphabetical spot check. No return
screens. Two symbols are diagnostic examples, not population estimates.
"""

from __future__ import annotations

from pathlib import Path
import tempfile
import json
from datetime import date
import numpy as np
import pandas as pd
from first_data import unpack, targets, eligible, SEC, Account
from first_raw import read, STRESS
from quotes import CACHE, HISTORY, compile_tool, epoch_ms, fetch, runscan, sha
from public_data import T, SRC
from market import csv

OUT = CACHE / "flash"
DAY = date(2025, 10, 10)
ASSETS = ("AAVE", "ADA")


def source(s, kind, scope):
    date_text = str(DAY) if scope == "daily" else str(DAY)[:7]
    sym = s + "USDT"
    u = HISTORY + f"{scope}/{kind}/{sym}/{sym}-{kind}-{date_text}.zip"
    base = OUT / f"{s}_{kind}_{scope}"
    out = base.with_suffix(".npz")
    fp = base.with_suffix(".json")
    if out.exists() and fp.exists():
        r = json.loads(fp.read_text())
        if sha(out) == r["data"]:
            with np.load(out) as f:
                return f["ticks"], r
    raw = kind == "trades"
    binary = compile_tool("first_raw" if raw else "firstscan")
    with tempfile.TemporaryDirectory(dir=OUT) as folder:
        f, dg, n = fetch(u, Path(folder))
        b = runscan(binary, f, [epoch_ms(DAY)], False)
        if raw:
            y, c = read(b.stdout)
            y = y[:, 0]
        else:
            y, c = unpack(b.stdout)
    assert c["reverse"] == c["id_back"] == c["dupes"] == 0
    np.savez_compressed(out, ticks=y)
    r = dict(
        symbol=sym,
        day=str(DAY),
        kind=kind,
        scope=scope,
        url=u,
        sha256=dg,
        bytes=n,
        **c,
        data=sha(out),
    )
    fp.write_text(json.dumps(r))
    print(sym, kind, scope, c["gaps"], y[:, 3].sum(), flush=True)
    return y, r


def first_px(y):
    i = np.arange(1440) * 60
    take = (y[:, 0] > 0).reshape(-1, 60).argmax(1)
    return y[i + take, 0]


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    raw, summary, detail = [], [], []
    a = Account()
    z = eligible(False)
    for s in ASSETS:
        g = z[(z.symbol == s) & (z.day == STRESS)]
        schedules = [i for _, d, i in targets(g) if d == STRESS]
        k = schedules[0] if schedules else np.array([], dtype=int)
        row = a.z.index[(a.z.day == STRESS) & a.z.symbol.eq(s)]
        assert len(row) == 1
        v = a.tape[row[0]].astype(float)
        ref = v[:, 1] * v[:, 3]
        assert np.isfinite(ref).all()
        detail.append(pd.DataFrame(dict(symbol=s, minute=np.arange(1440), ref=ref)))
        for kind in ("trades", "aggTrades"):
            daily = None
            for scope in ("daily", "monthly"):
                y, r = source(s, kind, scope)
                raw.append(r)
                if daily is None:
                    daily = y
                vol = y[:, 3].reshape(-1, 60).sum(1)
                deficit = ref - vol
                missing = np.flatnonzero(deficit > 1 + ref * 1.0e-5)
                cash = ref.sum()
                change = (np.abs(y - daily) > 1e-8).any(axis=1)
                assert len(y) == SEC
                bias = first_px(y)
                detail[-1][f"{kind}_{scope}"] = vol
                summary.append(
                    dict(
                        symbol=s,
                        kind=kind,
                        scope=scope,
                        used_rows=r["rows"] - r["pre"] - r["post"],
                        gaps=r["gaps"],
                        ref=cash,
                        volume=vol.sum(),
                        shortfall=deficit.sum() / cash,
                        missing_minutes=len(missing),
                        first_short=missing[0] if len(missing) else -1,
                        last_short=missing[-1] if len(missing) else -1,
                        peak_minute=int(deficit.argmax()),
                        peak_shortfall=deficit.max(),
                        peak_fraction=(deficit / ref).max(),
                        peak_official_price=v[deficit.argmax(), 0],
                        peak_source_price=bias[deficit.argmax()],
                        open_diff=int((np.abs(bias - v[:, 0]) > 1e-9).sum()),
                        seconds_with_trades=int((y[:, 0] > 0).sum()),
                        changed_seconds=change.sum(),
                        tested_seconds=len(k),
                        changed_near_signal=change[k].sum(),
                    )
                )
    csv(pd.DataFrame(raw), SRC / "flash.csv")
    csv(pd.DataFrame(summary), T / "flash.csv")
    csv(pd.concat(detail), T / "flash_volume.csv.gz")


if __name__ == "__main__":
    run()
