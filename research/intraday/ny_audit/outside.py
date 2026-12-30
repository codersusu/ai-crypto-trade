"""Public observations for both rolling models. Do not repair with later prices."""

from concurrent.futures import ThreadPoolExecutor
import argparse
import json
import time
import io
import hashlib
import numpy as np
import pandas as pd
from common import WARM, DEC, MAJORS, CACHE, SRC, csv, get, cache_bytes, ms


def load_page(path, url, check):
    if path.exists():
        body = path.read_bytes()
    else:
        body = get(url)
        check(body)
        cache_bytes(path, body)
        time.sleep(0.26)
    return check(body), hashlib.sha256(body).hexdigest()


def fetch(kind, asset):
    folder = CACHE / kind
    out = []
    manifest = []
    if kind == "coinbase":
        span, step, scale = 3 * 86400, 900, 1
        cols = ["start", "low", "high", "open", "close", "volume"]

        def parse(b):
            x = json.loads(b)
            if not isinstance(x, list):
                raise ValueError(str(x)[:140])
            return x
    else:
        span, step, scale = 28 * 86400, 3600, 1000
        cols = ["start", "open", "high", "low", "close"]

        def parse(b):
            x = json.loads(b)["result"]
            if x.get("continuation") not in (None, 0):
                raise ValueError(x.get("continuation"))
            return x["data"]

    begin = (
        ms(WARM if kind == "coinbase" else pd.Timestamp("2021-03-01", tz="UTC")) // 1000
    )
    stop = ms(DEC) // 1000
    for i, a in enumerate(range(begin, stop, span)):
        b = min(a + span, stop)
        if kind == "coinbase":
            url = f"https://api.exchange.coinbase.com/products/{asset}-USD/candles?granularity=900&start={a}&end={b}"
        else:
            url = f"https://www.deribit.com/api/v2/public/get_volatility_index_data?currency={asset}&start_timestamp={a * 1000}&end_timestamp={b * 1000 - 1}&resolution=3600"
        path = folder / f"{asset}_{a}_{b}.json"
        for k_try in range(8):
            try:
                data, raw_hash = load_page(path, url, parse)
                break
            except OSError as err:
                if (
                    k_try == 7
                    or kind != "dvol"
                    or getattr(err, "response", None) is None
                    or b"13025" not in err.response.content
                ):
                    raise
                time.sleep(2 + k_try * 1.5)
        k = pd.DataFrame(data, columns=cols, dtype=float)
        stamp = k.start.to_numpy()
        left = (stamp >= a * scale) & (stamp < b * scale)
        x = k[left].copy()
        assert np.all(x.start % (step * scale) == 0) and np.isfinite(x.to_numpy()).all()
        rev = int((np.diff(x.start) * (1 if kind == "dvol" else -1) < 0).sum())
        ok = (
            (x.low > 0)
            & (x.low <= x.open)
            & (x.low <= x.close)
            & (x.high >= x.open)
            & (x.high >= x.close)
        )
        if kind == "coinbase":
            ok &= x.volume >= 0
        clean = x[ok].drop_duplicates()
        clean = clean[~clean.start.duplicated(keep=False)].sort_values("start")
        clean["start"] = (clean.start * (1000 // scale)).astype("int64")
        logical = hashlib.sha256(
            clean.to_csv(index=False, float_format="%.15g").encode()
        ).hexdigest()
        manifest.append(
            dict(
                kind=kind,
                asset=asset,
                begin_s=a,
                end_s=b,
                expected=(b - a) // step,
                returned=len(k),
                outside=len(k) - len(x),
                unique=len(clean),
                invalid=int((~ok).sum()),
                duplicate=int(x.start.duplicated().sum()),
                reverse=rev,
                missing=(b - a) // step - len(clean),
                sha256=raw_hash,
                parsed=logical,
                url=url,
            )
        )
        out.append(clean)
        if i % 50 == 0:
            print(
                kind,
                asset,
                i,
                round((a - begin) / (stop - begin), 3),
                len(clean),
                flush=True,
            )
    full = pd.concat(out, ignore_index=True)
    assert full.start.is_unique and full.start.is_monotonic_increasing
    full.to_parquet(CACHE / f"{kind}_{asset}.parquet", index=False)
    csv(manifest, f"{kind}_{asset}.csv.gz", SRC)
    print(
        "complete",
        kind,
        asset,
        len(full),
        sum(m["missing"] for m in manifest),
        flush=True,
    )


def fred():
    info = []
    for name in ("NASDAQ100", "VIXCLS"):
        url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={name}"

        def parse(z):
            return pd.read_csv(
                io.BytesIO(z), parse_dates=[0], index_col=0, na_values="."
            )

        t, h = load_page(CACHE / f"{name}.csv", url, parse)
        assert (
            t.index.is_unique
            and t.index.is_monotonic_increasing
            and t[name].dropna().gt(0).all()
        )
        t = t.loc["2020-01-01":"2026-12-28"]
        info.append(
            dict(
                series=name,
                first=t.index[0],
                last=t.index[-1],
                nonempty=t[name].notna().sum(),
                empty=t[name].isna().sum(),
                url=url,
                sha256=h,
            )
        )
    csv(info, "fred.csv", SRC)
    print(info, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("sources", nargs="*", default=["fred", "coinbase", "dvol"])
    names = p.parse_args().sources
    with ThreadPoolExecutor(max_workers=5) as pool:
        tasks = [
            pool.submit(fetch, k, s)
            for k in ("coinbase", "dvol")
            if k in names
            for s in MAJORS
        ]
        if "fred" in names:
            tasks.insert(0, pool.submit(fred))
        for task in tasks:
            task.result()
