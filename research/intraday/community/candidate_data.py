"""Independent daily data for two previously identified ETHUSDC candidates.

Only December 1-27, 2026. Preserve the earlier USDT choice and fee experiments.
"""

from __future__ import annotations

from pathlib import Path
import tempfile
import json
from unittest.mock import patch

import numpy as np
import pandas as pd

from bars import single
from market import compare, csv
from public_data import (
    CACHE,
    D1,
    HISTORY,
    SRC,
    T,
    ROOT,
    acquire,
    fees,
    cal,
    sha,
    epoch_ms,
    fetch,
)
from through_data import COIN, TOL, resting, scan
import tape

N = (tape.HOLD_STOP - D1).days
TAG = D1.isoformat()[:7]
DAYS = list(cal(D1, tape.HOLD_STOP))
SUB = CACHE / "candidate"
FOREX = "USDCUSDT"
assert N == len(DAYS) == 27


def bars(k):
    return np.concatenate([single(k, COIN, str(d))[0] for d in DAYS])


def rates():
    from public_data import funding

    x = funding(COIN, True)
    x["sec"] = (x.fundingTime - epoch_ms(D1)) // 1000
    assert x.symbol.eq(COIN).all() and len(x) == N * 3 and x.api_mark.gt(0).all()
    np.testing.assert_array_equal(x.sec, np.arange(0, N * 86400, 28800))
    return x.assign(px=x.api_mark, proxy=False, hi=x.api_mark, lo=x.api_mark)


def conversion():
    first = single("spot", FOREX, str(DAYS[0]))[0][0]
    last = single("spot", FOREX, str(DAYS[-1]))[0][-1]
    assert first[4] > 0 and last[4] > 0 and last[3] > 0 and first[0] > 0
    return first[0], last[3]


def accuracy(bar, printed):
    assert bar.shape == printed.shape == (1440, 9)
    ok = np.isfinite(bar).all(axis=1)
    mismatch = ok & ((bar[:, 4] > 0) != (printed[:, 4] > 0))
    active = ok & (bar[:, 4] > 0) & (printed[:, 4] > 0)
    gap = np.abs(bar[active] - printed[active]) > TOL
    return dict(
        raw_valid=int(ok.sum()),
        raw_active=int(active.sum()),
        raw_activity=int(mismatch.sum()),
        raw_diff=int(gap.any(1).sum()),
        raw_price=int(gap[:, :4].any(1).sum()),
        raw_count=int(gap[:, 6].sum()),
    )


def prints(day, k, previous):
    path = SUB / f"prints_{day}"
    f = path.with_suffix(".npz")
    stamp = path.with_suffix(".json")
    url = f"{HISTORY}daily/trades/{COIN}/{COIN}-trades-{day}.zip"
    px = resting(np.r_[previous, k[:-1, 3]])
    if stamp.exists():
        a = json.loads(stamp.read_bytes())
        assert (
            a["url"] == url
            and a["scanner"] == sha(ROOT / "throughscan.cpp")
            and a["digest"] == sha(f)
        )
        with np.load(f) as z:
            p, raw = z["p"], z["raw"]
    else:
        with tempfile.TemporaryDirectory(dir=CACHE) as td:
            folder = Path(td)
            archive, digest, n = fetch(url, folder, timeout=140)
            p, raw, stats = scan(archive, folder, epoch_ms(day), px)
        np.savez_compressed(f, p=p, raw=raw)
        a = dict(
            kind="trades",
            tag=str(day),
            symbol=COIN,
            bytes=n,
            url=url,
            sha256=digest,
            scanner=sha(ROOT / "throughscan.cpp"),
            digest=sha(f),
            **stats,
        )
        stamp.write_text(json.dumps(a))
    np.testing.assert_array_equal(p[:, :, 0], px[:, :, 0])
    return a, accuracy(k, raw)


def saved():
    base = SUB / (COIN + "_" + TAG)
    meta = json.loads(base.with_suffix(".json").read_bytes())
    assert meta["parser"] == sha(ROOT / "tapescan.cpp")
    assert meta["minute"] == sha(base.with_suffix(".npz"))
    assert meta["sec"] == sha(base.with_suffix(".zst"))
    with np.load(base.with_suffix(".npz")) as z:
        minute = z["minute"]
    with patch.object(tape, "OUT", SUB):
        sec = tape.load(COIN, TAG)
    assert minute.shape == (1440 * N, 14) and sec.shape == (86400 * N, 5)
    return minute, sec


def load_proof():
    raw = []
    for d in DAYS:
        f = SUB / f"prints_{d}"
        r = json.loads(f.with_suffix(".json").read_bytes())
        assert (
            r["scanner"] == sha(ROOT / "throughscan.cpp")
            and sha(f.with_suffix(".npz")) == r["digest"]
        )
        with np.load(f.with_suffix(".npz")) as z:
            raw.append(z["p"])
    x = np.concatenate(raw)
    assert x.shape == (N * 1440, 2, 4)
    return x


def main():
    SUB.mkdir(parents=True, exist_ok=True)
    records = fees(COIN, True)
    rates()
    for d in (DAYS[0], DAYS[-1]):
        records.append(acquire("spot", FOREX, str(d)))
    print("fx boundaries", conversion(), flush=True)
    for k in ("m1", "mark1"):
        for d in DAYS:
            records.append(acquire(k, COIN, str(d)))
    with patch.object(tape, "OUT", SUB):
        info = tape.get_month(COIN, D1)
    assert len(info["raw"]) == N
    for z in info["raw"]:
        rec = dict(z)
        records.append(
            dict(kind="aggTrades", tag=rec.pop("period"), scanner=info["parser"], **rec)
        )
    minute, _ = saved()
    previous = single("m1", COIN, "2026-11")[0][-1, 3]
    outcomes = []
    for i, d in enumerate(DAYS):
        k, q = single("m1", COIN, str(d))
        _, m = single("mark1", COIN, str(d))
        rec, check = prints(d, k, previous)
        records.append(rec)
        previous = k[-1, 3]
        outcomes.append(
            dict(
                day=str(d),
                missing=q["missing"],
                mark_missing=m["missing"],
                empty=q["empty"],
                **check,
                **compare(k, minute[i * 1440 : (i + 1) * 1440]),
            )
        )
        print(str(d), rec["rows"], check["raw_diff"], flush=True)
    assert len(records) == 4 * N + 3
    frame = pd.DataFrame(records)
    for key in (
        tape.KEYS + "skips first_id last_id excluded_rpi at_arrival rpi_field".split()
    ):
        if key in frame:
            frame[key] = pd.array([x.get(key) for x in records], dtype="Int64")
    csv(frame, SRC / "candidate_archives.csv.gz")
    csv(pd.DataFrame(outcomes), T / "candidate_precision.csv")
    csv(rates()["fundingTime sec rate px".split()], T / "candidate_funding.csv")


if __name__ == "__main__":
    main()
