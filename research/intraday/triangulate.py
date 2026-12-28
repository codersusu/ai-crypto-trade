"""Trace material 1m/5m disagreements and simultaneous zero-volume outages.

The membership rule, performance and trade timestamps never select audit rows.
For disk efficiency keep only locally derived minute aggregates plus the
exchange file checksums for new transaction days. Public tables are summaries.
"""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import io
import json
import urllib.parse
import urllib.error
import numpy as np
import pandas as pd
from archive import CACHE, SOURCE, TABLE, URL, get
from panel import CAL, calendar, panel, raw_bars, Q, B, V, C, COUNT, LOW, HIGH
from repair import from_prints
from disputes import DAYS

BASE = CACHE / "corroborate"


def load_prints(pair, day):
    item = f"{pair}-trades-{day}.zip"
    url = URL + "daily/trades/" + urllib.parse.quote(pair + "/" + item)
    cache = CACHE / "prints" / item
    saved = BASE / f"{pair}_{day}.npy"
    meta = saved.with_suffix(".json")
    if meta.exists() and saved.exists():
        rec = json.loads(meta.read_text())
        assert sha256(saved.read_bytes()).hexdigest() == rec["local_hash"]
        if "conflict_ids" in rec:
            return np.load(saved), rec
    rec = dict(day=day, pair=pair, url=url)
    try:
        if cache.exists():
            b = cache.read_bytes()
        else:
            b = get(url, wait=180)
        check = cache.with_suffix(".CHECKSUM")
        remote = (
            check.read_text() if check.exists() else get(url + ".CHECKSUM").decode()
        )
        dg = sha256(b).hexdigest()
        assert remote.split()[0] == dg
    except urllib.error.HTTPError as ex:
        if ex.code != 404:
            raise
        return None, dict(rec, bytes=0, status="404")
    x = from_prints(io.BytesIO(b), day, audit=rec)
    np.save(saved, x)
    rec.update(
        status="ok",
        bytes=len(b),
        sha256=dg,
        local_hash=sha256(saved.read_bytes()).hexdigest(),
    )
    meta.write_text(json.dumps(rec))
    return x, rec


def jobs():
    z, r = calendar()
    comp = panel("conflict")
    m = panel("minute")
    simultaneous = np.zeros((len(r), 1440), bool)
    # A half-universe loss of prints is examined even if both bars agree.
    for i in range(0, len(r), 32):
        v = m[r[i : i + 32], :, 3]
        simultaneous[i : i + 32] = (v == 0).sum(axis=1) >= 18
    shared = np.flatnonzero(simultaneous.any(1))
    out = []
    for i in r.ravel():
        row = comp[i]
        idx = np.flatnonzero(row != 0)
        if not len(idx):
            continue
        if z.loc[i, "symbol"] == "LUNA@" and z.loc[i, "date"] in pd.to_datetime(
            ["2022-05-13", "2022-05-14"]
        ):
            continue
        out.append(i)
    extra = np.unique(np.r_[shared, CAL.get_indexer(DAYS)])
    selected = np.union1d(out, r[extra].ravel()).astype(int)
    return z, comp, simultaneous, selected


def repack(x):
    out = x.reshape(288, 5, 9)
    return np.column_stack(
        [
            np.nansum(out[:, :, [5, 8, 4, 6]], axis=1),
            out[:, -1, 3],
            out[:, :, 2].min(1),
            out[:, :, 1].max(1),
        ]
    )


def compare(a, b):
    # Check every reported field down to individual counts. For a print
    # aggregate we use the last observed execution and actual trade extrema.
    mask = np.isclose(a, b, rtol=1e-8, atol=1e-6)
    return mask[:4].all() and (b[3] == 0 or mask[4:].all())


def analyze(job):
    idx, day, pair, shared, flags, flow, tape = job
    x, source = load_prints(pair, day)
    holes = np.flatnonzero(flags < 0)
    bad = np.flatnonzero(flags > 0)
    status = dict(
        row=idx,
        day=day,
        pair=pair,
        status=source["status"],
        conflicts=len(bad),
        unpaired=len(holes),
        zero_market=int(shared.sum()),
        designated=day in DAYS,
    )
    if x is None:
        return status, source, []
    vwap = np.nan_to_num(tape[:, 1]) * np.nan_to_num(tape[:, 3])
    v = x[:, 6] > 0
    active = tape[:, 3] > 0
    mask = ~np.isclose(vwap, np.nan_to_num(x[:, 5]), rtol=1e-7, atol=1e-5)
    status.update(
        tape=int(np.nansum(x[:, 6])),
        original=int(np.nansum(flow[:, COUNT])),
        recovered=int((v & ~active).sum()),
        vanished=int((~v & active).sum()),
        recovered_shared=int((v & ~active & shared).sum()),
        quote_disagreements=int(mask.sum()),
    )
    rows = []
    if len(holes) + len(bad):
        bars = raw_bars("m5", pair, day[:7])[0][int(day[-2:]) - 1].copy()
        if np.any(~np.isfinite(bars[:, 0])):
            daily = raw_bars("m5", pair, day)[0][0]
            use = ~np.isfinite(bars[:, 0])
            bars[use] = daily[use]
        parts = repack(x)
        for k in np.flatnonzero(flags != 0):
            a = flow[k, [Q, B, V, COUNT, C, LOW, HIGH]]
            b = bars[k, [5, 8, 4, 6, 3, 2, 1]]
            c = parts[k].copy()
            piece = x[k * 5 : k * 5 + 5]
            live = piece[piece[:, 6] > 0]
            if len(live):
                c[4:] = [live[-1, 3], live[:, 2].min(), live[:, 1].max()]
            first = bool(compare(a, c))
            second = bool(compare(b, c))
            rows.append(
                dict(
                    day=day,
                    pair=pair,
                    minute=k * 5,
                    flag=int(flags[k]),
                    matches_m1=first,
                    matches_m5=second,
                    count_m1=a[3],
                    count_m5=b[3],
                    count_tape=c[3],
                    amount_m1=a[0],
                    amount_m5=b[0],
                    amount_tape=c[0],
                    taker_buy_m1=a[1],
                    taker_buy_m5=b[1],
                    taker_buy_tape=c[1],
                )
            )
    return status, source, rows


def main():
    BASE.mkdir(parents=True, exist_ok=True)
    z, comp, simultaneous, selected = jobs()
    m = panel("minute")
    f = panel("flow")
    items = [
        (
            i,
            z.loc[i, "date"].strftime("%Y-%m-%d"),
            z.loc[i, "pair"],
            simultaneous[z.loc[i, "day"]],
            comp[i],
            f[i],
            m[i],
        )
        for i in selected
    ]
    print("Inspecting", len(items), "contract days", flush=True)
    stat = []
    source = []
    rows = []
    with ThreadPoolExecutor(2) as pool:
        for i, (s, rec, results) in enumerate(pool.map(analyze, items)):
            stat.append(s)
            source.append(rec)
            rows.extend(results)
            if (i + 1) % 25 == 0:
                print(i + 1, flush=True)
    src = pd.DataFrame(source).drop(columns="local_hash", errors="ignore")
    src.to_csv(SOURCE / "triangulation.csv", index=False)
    stat = pd.DataFrame(stat).sort_values(["day", "pair"])
    stat.to_csv(TABLE / "triangulation.csv", index=False)
    detail = pd.DataFrame(rows).sort_values(["day", "minute", "pair"])
    detail.to_csv(TABLE / "cross_resolution.csv", index=False, float_format="%.12g")
    print(stat.status.value_counts().to_dict(), flush=True)
    print(
        stat[
            ["tape", "recovered", "vanished", "recovered_shared", "quote_disagreements"]
        ].sum()
    )
    print(detail.groupby(["flag", "matches_m1", "matches_m5"]).size())


if __name__ == "__main__":
    main()
