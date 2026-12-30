"""Independent Binance archive decoder. Fixed UTC grids; missing stays missing."""

import argparse
import io
import zipfile
import numpy as np
import pandas as pd
import requests
from common import (
    WARM,
    START,
    END,
    DEC,
    MAJORS,
    SIDE,
    CACHE,
    SRC,
    OLD,
    csv,
    get,
    cache_bytes,
    ms,
    digest,
)

BASE = "https://data.binance.vision/data/"
AUX = OLD / "cache/aux"
COLUMNS = "o h l c v q n V Q".split()
FREQUENCY = {
    "m1": "klines",
    "spot": "klines",
    "mark1": "markPriceKlines",
    "oi": "metrics",
    "fund": "fundingRate",
}
BINS = OLD.parent / "cache"
API = "https://fapi.binance.com/fapi/v1/"


def location(kind, asset, tag):
    pair = asset + "USDT"
    section = "spot" if kind == "spot" else "futures/um"
    cadence = "daily" if len(tag) == 10 else "monthly"
    folder = FREQUENCY[kind]
    freq = folder if kind in ("oi", "fund") else "1m"
    stem = f"{pair}-{freq}-{tag}.zip"
    uri = (
        f"{BASE}{section}/{cadence}/{folder}/{pair}/"
        + ("1m/" if freq == "1m" else "")
        + stem
    )
    default = CACHE / "vision" / kind / stem
    for target in [BINS / kind / stem, AUX / kind / stem, default]:
        if target.is_file() and target.with_suffix(".CHECKSUM").exists():
            return target, uri
    return default, uri


def package(kind, asset, tag):
    f, u = location(kind, asset, tag)
    info = dict(kind=kind, asset=asset, period=tag, url=u)
    check = f.with_suffix(".CHECKSUM")
    if not check.exists() or not f.exists():
        try:
            checksum = get(u + ".CHECKSUM")
            body = get(u)
        except requests.HTTPError as e:
            if e.response.status_code == 404:
                return None, dict(**info, sha256="404", bytes=0)
            raise
        cache_bytes(f, body)
        cache_bytes(check, checksum)
    dg = digest(f)
    if dg != check.read_text().split()[0]:
        raise IOError(f"archive checksum mismatch {u}")
    with zipfile.ZipFile(f) as z:
        assert len(z.namelist()) == 1
        raw = z.read(z.namelist()[0])
    return raw, dict(**info, sha256=dg, bytes=f.stat().st_size)


def dates(tag):
    a = pd.Timestamp(tag, tz="UTC")
    return a, a + (pd.Timedelta(days=1) if len(tag) == 10 else pd.offsets.MonthBegin(1))


def unpack_minute(raw, kind, tag):
    a, b = dates(tag)
    n = (b - a).days * 1440
    dim = 4 if kind == "mark1" else 9
    z = np.full((n, dim), np.nan)
    expected = 1000 if kind == "spot" and tag >= "2025-01" else 1
    quality = dict(
        expected=n,
        unit="us" if expected == 1000 else "ms",
        rows=0,
        reverse=0,
        duplicates=0,
        conflict=0,
        invalid=0,
        missing=n,
        empty=0,
    )
    if raw is None:
        return z, quality
    df = pd.read_csv(
        io.BytesIO(raw),
        header=None,
        skiprows=0 if raw[:1].isdigit() else 1,
        usecols=range(11),
    )
    quality.update(rows=len(df), reverse=int((df[0].diff() < 0).sum()))
    unique = df.drop_duplicates()
    overlaps = unique[0].duplicated(keep=False)
    y = unique[~overlaps]
    quality.update(duplicates=len(df) - len(unique), conflict=int(overlaps.sum()))
    unit = 1000 if y[0].min() > 1e14 else 1
    if unit != expected:
        raise ValueError((tag, kind, unit))
    t = y[0].to_numpy(dtype="i8")
    index, rem = np.divmod(t - ms(a) * unit, 60000 * unit)
    ok = (
        (index >= 0)
        & (index < n)
        & (rem == 0)
        & (y[6].to_numpy() - t + 1 == 60000 * unit)
    )
    values = y[[1, 2, 3, 4, 5, 7, 8, 9, 10]].to_numpy(dtype="f8")
    o, h, low, c, v, q, ntr, buy, bq = values.T
    ok &= (
        np.isfinite(values[:, :dim]).all(1)
        & (low > 0)
        & (h >= o)
        & (h >= c)
        & (low <= o)
        & (low <= c)
    )
    if dim == 9:
        ok &= (
            (values[:, 4:] >= 0).all(1)
            & (buy <= v + 1e-7)
            & (bq <= q + 1e-5)
            & ((v == 0) == (q == 0))
            & ((ntr == 0) == (v == 0))
        )
    z[index[ok]] = values[ok, :dim]
    quality.update(
        invalid=int((~ok).sum()),
        missing=n - int(ok.sum()),
        empty=int(((v == 0) & ok).sum()) if dim == 9 else 0,
    )
    return z, quality


def all_minutes(asset, kind, stop=DEC):
    begin = START if kind == "mark1" else WARM
    pieces = []
    audit = []
    dateset = list(
        pd.date_range(begin, END, inclusive="left", freq="MS").strftime("%Y-%m")
    )
    if stop > END:
        dateset += list(
            pd.date_range(END, stop, inclusive="left", freq="D").strftime("%Y-%m-%d")
        )
    for tag in dateset:
        raw, rec = package(kind, asset, tag)
        z, q = unpack_minute(raw, kind, tag)
        gap = ~np.isfinite(z[:, 0])
        replaced = 0
        if gap.any() and len(tag) == 7 and raw is not None:
            for d in np.unique(np.flatnonzero(gap) // 1440):
                day = (dates(tag)[0] + pd.Timedelta(days=int(d))).strftime("%Y-%m-%d")
                r, m = package(kind, asset, day)
                p, v = unpack_minute(r, kind, day)
                view = z[1440 * d : 1440 * (d + 1)]
                ok = ~np.isfinite(view[:, 0]) & np.isfinite(p[:, 0])
                view[ok] = p[ok]
                replaced += ok.sum()
                audit.append(
                    dict(**m, **v, role="gap_day", filled=ok.sum(), unresolved=0)
                )
        audit.append(
            dict(
                **rec,
                **q,
                role="primary",
                filled=replaced,
                unresolved=q["missing"] - replaced,
            )
        )
        pieces.append(z)
    a = np.concatenate(pieces)
    assert len(a) == (stop - begin).days * 1440
    keep = COLUMNS[:4] if kind == "mark1" else COLUMNS
    if asset not in MAJORS:
        keep = ["c", "v"]
    if kind == "spot":
        keep = ["c", "v", "q", "V", "Q"]
    idx = [COLUMNS.index(k) for k in keep]
    data = pd.DataFrame(a[:, idx], columns=keep)
    data.to_parquet(CACHE / f"{kind}_{asset}.parquet", index=False, compression="zstd")
    csv(audit, f"{kind}_{asset}.csv.gz", SRC)
    print(
        asset,
        kind,
        len(data),
        "missing",
        np.isnan(a[:, 0]).sum(),
        "no volume",
        sum(i["empty"] for i in audit if i["role"] == "primary"),
        "files",
        len(audit),
        flush=True,
    )


def open_interest(asset):
    out = []
    audit = []
    for d in pd.date_range(pd.Timestamp("2021-12-01", tz="UTC"), DEC, inclusive="left"):
        day = d.strftime("%Y-%m-%d")
        raw, info = package("oi", asset, day)
        frame = np.full(288, np.nan)
        count = rev = bad = dups = conflict = 0
        if raw:
            z = pd.read_csv(
                io.BytesIO(raw), usecols=["create_time", "symbol", "sum_open_interest"]
            )
            count = len(z)
            stamp = pd.to_datetime(
                z.create_time, utc=True, format="%Y-%m-%d %H:%M:%S", errors="coerce"
            )
            rev = (stamp.diff().dt.total_seconds() < 0).sum()
            value = pd.to_numeric(z.sum_open_interest, errors="coerce")
            mins = (stamp - d).dt.total_seconds() / 300
            valid = (
                (z.symbol == asset + "USDT")
                & mins.between(0, 287)
                & (mins % 1 == 0)
                & (value > 0)
                & np.isfinite(value)
            )
            bad = (~valid).sum()
            x = pd.DataFrame(dict(slot=mins[valid], oi=value[valid])).drop_duplicates()
            dupe = x.slot.duplicated(keep=False)
            dups = valid.sum() - len(x)
            conflict = dupe.sum()
            r = x[~dupe]
            frame[r.slot.to_numpy(dtype="i8")] = r.oi
        out.append(pd.DataFrame(dict(start=ms(d) + np.arange(288) * 300000, oi=frame)))
        audit.append(
            dict(
                **info,
                rows=count,
                duplicates=dups,
                conflict=conflict,
                invalid=bad,
                reverse=rev,
                missing=np.isnan(frame).sum(),
            )
        )
    x = pd.concat(out, ignore_index=True)
    assert x.start.is_unique
    x.to_parquet(CACHE / f"oi_{asset}.parquet", index=False)
    csv(audit, f"oi_{asset}.csv.gz", SRC)
    print("oi", asset, len(x), x.oi.isna().sum(), flush=True)


def minute_frame(asset, kind="m1"):
    path = CACHE / f"{kind}_{asset}.parquet"
    x = pd.read_parquet(path)
    if kind == "mark1":
        x.index += int((START - WARM).days) * 1440
    return x


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("kind", choices=("m1", "spot", "oi", "mark1", "aux"))
    p.add_argument("--asset", nargs="+", choices=MAJORS + SIDE)
    opts = p.parse_args()
    for s in opts.asset or (SIDE if opts.kind == "aux" else MAJORS):
        if opts.kind == "oi":
            open_interest(s)
        else:
            all_minutes(s, "m1" if opts.kind == "aux" else opts.kind)
