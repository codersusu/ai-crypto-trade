"""Time intersection, not a way to filter trades by later data quality."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd
from market import csv
from bars import single
from public_data import CACHE, T, epoch_ms, monthdays, D1, fetch, sha, ROOT
from through_data import COIN, START, STORE, TOL, scan, resting

BASE = CACHE / "conflict"


def detail(k, b, day):
    idx = pd.date_range(day, periods=len(k), freq="min")
    assert len(k) == len(b) and k.shape[1] == 9
    valid = np.isfinite(k).all(1)
    active = valid & (k[:, 4] > 0) & (b[:, 4] > 0)
    missing = valid & ((k[:, 4] > 0) != (b[:, 4] > 0))
    comp = (np.abs(k - b) > TOL) & active[:, None]
    mismatch = comp.any(1)
    x = pd.DataFrame(
        dict(
            utc=idx,
            active=active,
            missing=missing,
            mismatch=mismatch,
            price=comp[:, :4].any(1),
            volume=comp[:, 4],
            trades=comp[:, 6],
            taker=comp[:, 7],
            official_count=k[:, 6],
            raw_count=b[:, 6],
            official_quote=k[:, 5],
            raw_quote=b[:, 5],
            close_error_bp=np.where(
                active, (b[:, 3] - k[:, 3]) * 1e4 / np.where(active, k[:, 3], 1), 0
            ),
        )
    )
    return x.loc[~valid | mismatch | missing].copy()


def review(tag):
    root = STORE / tag
    z = json.loads(root.with_suffix(".json").read_bytes())
    stamp = BASE / (tag + ".csv")
    # Keep a CSV of disagreement minutes, no raw trade archive.
    meta = stamp.with_suffix(".json")
    if stamp.exists() and meta.exists():
        r = json.loads(meta.read_bytes())
        if r == [sha(stamp), z["sha256"], z["digest"], z["scanner"]]:
            return pd.read_csv(stamp, parse_dates=["utc"])
    assert (
        z["scanner"] == sha(ROOT / "throughscan.cpp")
        and sha(root.with_suffix(".npz")) == z["digest"]
    )
    info = pd.Period(tag, freq="M")
    k = single("m1", COIN, tag)[0]
    prev = single("m1", COIN, str(info - 1))[0][-1, 3]
    prices = resting(np.r_[prev, k[:-1, 3]])
    with tempfile.TemporaryDirectory(dir=CACHE) as td:
        folder = Path(td)
        archive, digest, n = fetch(z["url"], folder, timeout=300)
        assert digest == z["sha256"] and n == z["bytes"]
        p, bars, stats = scan(archive, folder, epoch_ms(info.start_time.date()), prices)
    assert all(stats[k] == z[k] for k in stats)
    with np.load(root.with_suffix(".npz")) as w:
        np.testing.assert_array_equal(w["limits"], p[:, :, 0])
        np.testing.assert_array_equal(w["ms"], p[:, :, 1])
        np.testing.assert_array_equal(w["lots"], p[:, :, 2:])
    data = detail(k, bars, str(info.start_time.date()))
    assert (
        data["mismatch"].sum() == z["diff_bars"]
        and data["missing"].sum() == z["inconsistent_activity"]
    )
    assert data["price"].sum() == z["diff_price"]
    stamp.parent.mkdir(exist_ok=True, parents=True)
    data.to_csv(stamp, index=False)
    meta.write_text(json.dumps([sha(stamp), z["sha256"], z["digest"], z["scanner"]]))
    return pd.read_csv(stamp, parse_dates=["utc"])


def flags():
    pieces = []
    for tag in monthdays(START, D1):
        info = json.loads((STORE / (tag + ".json")).read_bytes())
        if (
            info["diff_bars"]
            or info["inconsistent_activity"]
            or info["valid"] != info["minutes"]
        ):
            parts = review(tag)
            print(tag, len(parts), flush=True)
            pieces.append(parts)
    z = pd.concat(pieces, ignore_index=True)
    assert z.utc.is_unique and z.utc.is_monotonic_increasing
    csv(z, T / "through_anomalies.csv.gz")


def historical():
    x = pd.read_csv(T / "through_anomalies.csv.gz", parse_dates=["utc"])
    ix = (x.utc - pd.Timestamp(START)) // pd.Timedelta(minutes=1)
    mask = np.zeros((D1 - START).days * 1440, dtype=bool)
    assert ix.min() >= 0 and ix.max() < len(mask)
    mask[ix] = True
    return mask


def impact(rule, flags, r, f, bad):
    assert len(bad) % 1440 == 0
    signal = rule.tickets[:, 0].astype("i8")
    use = flags >= -4
    bad_order = bad[signal] & use
    e = r.entry.to_numpy("i8") // 60
    end = r.exit.to_numpy("i8") // 60
    minute = r.minute.to_numpy("i8")
    net = r.after.to_numpy() - r.before.to_numpy()
    values = np.r_[0, np.cumsum(bad)]
    day = bad.reshape(-1, 1440).any(1)
    days = np.r_[0, np.cumsum(day)]
    entered = bad[e]
    exited = bad[end]
    overlap = values[end + 1] > values[e]
    prior = values[minute] > values[np.maximum(0, minute - 15)]
    day_touch = days[end // 1440 + 1] > days[e // 1440]
    parts = f.second.to_numpy("i8") // 60
    exiting = f.why.to_numpy() != 0
    out = dict(
        submitted=use.sum(),
        trades=len(r),
        net=net.sum(),
        sent_bad=bad_order.sum(),
        accepted_bad=(bad_order & (flags >= -2)).sum(),
        expired_bad=(bad_order & (flags == -2)).sum(),
        no_size_bad=(bad_order & (flags == -1)).sum(),
        entry_bad=entered.sum(),
        exit_bad=exited.sum(),
        exit_legs_bad=(exiting & bad[parts]).sum(),
        prior15_bad=prior.sum(),
        overlap_bad=overlap.sum(),
        day_bad=day_touch.sum(),
        discount_minute=net.sum() - net[overlap].clip(min=0).sum(),
        discount_day=net.sum() - net[day_touch].clip(min=0).sum(),
    )
    assert (
        out["accepted_bad"]
        == out["expired_bad"] + out["entry_bad"] + out["no_size_bad"]
    )
    return out


def held():
    import candidate_data as c
    import candidate_replay as u

    x = c.bars("m1")
    a = []
    for d in c.DAYS:
        b = c.SUB / f"prints_{d}"
        with np.load(b.with_suffix(".npz")) as m:
            a.append(m["raw"])
    trouble = detail(x, np.concatenate(a), str(D1))
    out = np.zeros(len(x), dtype=bool)
    out[trouble.index] = True
    kilo, sec = c.saved()
    prior, mom = u.history()
    complete = np.vstack((prior, x))
    books = u.signals(complete, np.vstack((mom, kilo)))
    cut = (D1 - u.MAIN).days * 1440
    m = u.Market(
        COIN, complete[cut:], c.bars("mark1"), c.rates(), None, None, None, sec, None
    )
    y = u.grid(m)
    y[:, 2] = 20.0
    raw = c.load_proof()
    ref = pd.read_csv(T / "candidate_accounting.csv.gz").set_index(["rule", "scenario"])
    checks = []
    for k in u.RULES:
        b = u.window(books[k], cut)
        for mode in u.MODES:
            if mode in ("active", "gross"):
                continue
            _, r, f, audit, _, reason = u.simulate(b, sec, y, raw, mode)
            assert audit["movement_hash"] == ref.loc[(k, mode), "movement_hash"]
            checks.append(
                dict(symbol=COIN, rule=k, scenario=mode, **impact(b, reason, r, f, out))
            )
    csv(trouble, T / "candidate_anomalies.csv")
    csv(pd.DataFrame(checks), T / "candidate_intersection.csv")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("part", choices=("history", "held", "october"))
    args = cli.parse_args()
    if args.part == "history":
        flags()
    if args.part == "october":
        x = review("2025-10")
        print(len(x), x.utc.min(), x.utc.max())
    if args.part == "held":
        held()
