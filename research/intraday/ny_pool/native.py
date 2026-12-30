"""Public USD-M bookTicker receipt-bound snapshots. Online acquisition only."""

import argparse
import hashlib
import io
import json
import urllib.parse
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd

from agg import EPOCH, request
from base import HOURS, SRC, TEMP, read, save

FIRST, LAST = "2023-05-16", "2024-03-30"
ARCHIVE = "https://data.binance.vision/data/futures/um/daily/bookTicker/"
MINUTES = np.r_[1, *(h * 60 + np.arange(1, 60) for h in HOURS)]
DELAYS = np.array([500, 750, 5000, 5250])
CACHE = TEMP / "bbo"
FIELDS = (
    "update_id",
    "best_bid_price",
    "best_bid_qty",
    "best_ask_price",
    "best_ask_qty",
    "transaction_time",
    "event_time",
)


def universe():
    x = read("expanded", SRC)
    x = x.loc[x.date.between(FIRST, LAST)].reset_index(drop=True)
    assert len(x) == 312 and not x.oid.duplicated().any()
    return x


def times(a):
    t = EPOCH + a.day * 86400000 + a.t * 60000
    stamps = t + MINUTES[:, None] * 60000 + DELAYS
    assert (stamps // 86400000 == t // 86400000).all()
    return stamps


def parse(a, data):
    import pyarrow.csv as csv
    import pyarrow as pa

    stamp = times(a)
    cut = stamp.ravel()
    out = np.zeros((len(cut), 7))
    n = bad = back = 0
    prev = 0
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        assert len(z.namelist()) == 1
        with z.open(z.namelist()[0]) as f:
            s = f.readline().decode("utf-8-sig").strip().split(",")
            assert tuple(s) == FIELDS or (s[0].isdigit() and len(s) == 7), s
            head = int(s[0] == FIELDS[0])
        with z.open(z.namelist()[0]) as f:
            feed = csv.open_csv(
                f,
                read_options=csv.ReadOptions(
                    column_names=list(FIELDS),
                    skip_rows=head,
                    use_threads=False,
                    block_size=8 * 1024**2,
                ),
                convert_options=csv.ConvertOptions(
                    column_types={
                        k: pa.float64() if 1 <= i <= 4 else pa.int64()
                        for i, k in enumerate(FIELDS)
                    }
                ),
            )
            for batch in feed:
                v = [col.to_numpy() for col in batch.columns]
                seq, b, bv, p, pv, t, e = v
                if not len(t):
                    continue
                assert seq.max() < 2**53
                n += len(t)
                ok = (
                    (seq > 0)
                    & (b > 0)
                    & (p > b)
                    & (bv > 0)
                    & (pv > 0)
                    & (t > 0)
                    & (e > 0)
                    & np.isfinite(b + p + bv + pv)
                )
                bad += int((~ok).sum())
                pub = np.maximum(t, e)
                back += int(pub[0] < prev) + int((np.diff(pub) < 0).sum())
                prev = pub[-1]
                if pub.min() > cut[-1] or pub.max() < cut[0] - 5000:
                    continue
                # Of updates that have been published AND matched by the cutoff,
                # retain the greatest sequence ID. Late old messages cannot roll it back.
                ids = np.flatnonzero(ok)
                if not len(ids):
                    continue
                if (np.diff(pub[ids]) < 0).any():
                    ids = ids[np.argsort(pub[ids], kind="stable")]
                j = pub[ids].searchsorted(cut, "right") - 1
                maxima = np.maximum.accumulate(seq[ids])
                ix = np.maximum.accumulate(
                    np.where(seq[ids] == maxima, np.arange(len(ids)), 0)
                )
                row = ids[ix[np.maximum(j, 0)]]
                keep = (j >= 0) & (seq[row] > out[:, 0])
                if keep.any():
                    for k, g in enumerate(v):
                        out[keep, k] = g[row[keep]]
    assert n > 0 and (out[:, 5:] <= cut[:, None]).all()
    # Store offsets from the requested exchange time, never an investor's local time.
    known = out[:, 0] > 0
    out[known, 5:] = cut[known, None] - out[known, 5:]
    return out.reshape(*stamp.shape, 7), dict(
        rows=n,
        bad=bad,
        back=back,
        seen=int(known.sum()),
        fresh=int((known & (out[:, 5] <= 1000)).sum()),
    )


def download(a):
    target = CACHE / (str(a.oid) + ".npz")
    if target.exists():
        with np.load(target, allow_pickle=False) as q:
            return json.loads(str(q["meta"])), q["book"]
    s = urllib.parse.quote(a.symbol.rstrip("@") + "USDT")
    url = f"{ARCHIVE}{s}/{s}-bookTicker-{a.date}.zip"
    meta = dict(oid=a.oid, symbol=a.symbol, date=a.date, url=url, error="")
    try:
        check = request(url + ".CHECKSUM").decode().split()[0].lower()
        body = request(url)
        checksum = hashlib.sha256(body).hexdigest()
        assert checksum == check, (checksum, check)
        book, info = parse(a, body)
        meta.update(**info, sha256=checksum, bytes=len(body))
        np.savez_compressed(target, meta=json.dumps(meta), book=book)
        return meta, book
    except Exception as exc:
        meta.update(error=repr(exc))
        return meta, np.zeros((*times(a).shape, 7))


def prior_volume():
    # Keep one full prior-minute observation for every potential retry.
    from base import opens
    from extract import tape

    x = opens().loc[universe().oid]
    m, _ = tape()
    minute = x.t.to_numpy()[:, None] + MINUTES - 1
    assert minute.max() < 1440
    v = m[x.row.to_numpy()[:, None], minute, 3]
    assert np.isfinite(v).all() and (v >= 0).all()
    np.savez_compressed(
        SRC / "native_volume.npz", oid=x.oid.to_numpy(), minutes=MINUTES, volume=v
    )


def fetch(workers):
    CACHE.mkdir(parents=True, exist_ok=True)
    x = universe()
    out = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        todo = [pool.submit(download, r) for r in x.itertuples()]
        for fut in as_completed(todo):
            info, q = fut.result()
            out[info["oid"]] = (info, q)
            if info["error"]:
                print("issue", info["oid"], info["error"][:160], flush=True)
            if len(out) % 20 == 0:
                print("received", len(out), flush=True)
    m = pd.DataFrame([out[i][0] for i in x.oid])
    save(m, SRC / "native_archives.csv.gz")
    np.savez_compressed(
        SRC / "native_quotes.npz",
        oid=x.oid.to_numpy(),
        minutes=MINUTES,
        delays=DELAYS,
        quotes=np.stack([out[i][1] for i in x.oid]),
    )
    print("errors", m.error.ne("").sum(), flush=True)


def first_session():
    """Trace the missing first INJ eight-hour exit to monthly and adjacent files."""
    x = next(universe().itertuples())
    assert x.oid == 22218
    base = f"{ARCHIVE}INJUSDT/INJUSDT-bookTicker-2023-05-16.zip"
    month = base.replace("/daily/", "/monthly/").replace("-16.zip", ".zip")
    out = []
    with np.load(SRC / "native_quotes.npz") as f:
        sample = f["quotes"][0]
    for url in (base, month, base.replace("-16.zip", "-17.zip")):
        sha = request(url + ".CHECKSUM").decode().split()[0].lower()
        body = request(url)
        assert hashlib.sha256(body).hexdigest() == sha
        v, stats = parse(x, body)
        hit = (v[MINUTES > 480, :, 0] > 0) & (v[MINUTES > 480, :, 5] <= 1000)
        assert not hit.any()
        if url in (base, month):
            assert np.array_equal(v, sample)
        out.append(
            dict(
                oid=x.oid,
                date=x.date,
                url=url,
                sha256=sha,
                bytes=len(body),
                **stats,
                late_fresh=int(hit.sum()),
                identical=np.array_equal(sample, v),
            )
        )
    save(pd.DataFrame(out), SRC / "native_first.csv")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=4)
    fetch(p.parse_args().workers)
    prior_volume()
    first_session()
