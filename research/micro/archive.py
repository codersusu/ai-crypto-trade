"""Optional extraction of UNFI trade fragments and ±1 percentage-band snapshots from public Binance Data Vision."""

from pathlib import Path
from urllib.request import urlopen
from urllib.error import HTTPError
import time
import hashlib
import pandas as pd
from concurrent.futures import ThreadPoolExecutor, as_completed

P = Path(__file__).parent.resolve()
cache = P / "cache"
cache.mkdir(exist_ok=True)


def get(k):
    s, d, route = k
    fname = f"{s}USDT-{route}-{d}.zip"
    url = "https://data.binance.vision/data/futures/um/daily/" + route + "/" + s + "USDT/" + fname
    f = cache / fname
    if not f.exists():
        for i in range(3):
            try:
                with urlopen(url, timeout=100) as h:
                    raw = h.read()
                f.write_bytes(raw)
                break
            except HTTPError as e:
                if e.code in [400, 403, 404] or i == 2:
                    return url, "", "HTTP" + str(e.code), None
            except Exception:
                if i == 2:
                    raise
                time.sleep(2**i)
    digest = hashlib.sha256(f.read_bytes()).hexdigest()
    if route == "aggTrades":
        v = pd.read_csv(f, header=None, names="id price vol first last t sell".split())
        start = pd.Timestamp(d).value // 1000000
        v["minute"] = (v.t - start) // 60000
        assert v.minute.min() == 0 and v.minute.max() == 1439
        v = v[v.minute.isin([1162, 1163, 1164, 1167, 1177, 1222, 1398, 1399])].copy()
        return url, digest, "ok", v
    v = pd.read_csv(f)
    v["timestamp"] = pd.to_datetime(v.timestamp)
    v = v[v.percentage.abs() == 1].copy()
    v["symbol"] = s
    return url, digest, "ok", v


if __name__ == "__main__":
    records = pd.read_csv(P / "exposure.csv", na_filter=False)[["focus", "date"]].drop_duplicates()
    requests = [(s, d, "bookDepth") for s, d in records.values] + [
        ("UNFI", "2022-06-07", "aggTrades")
    ]
    result = []
    slices = []
    with ThreadPoolExecutor(4) as pool:
        future = {pool.submit(get, k): k for k in requests}
        for task in as_completed(future):
            k = future[task]
            url, digest, status, v = task.result()
            result.append([*k, url, digest, status, 0 if v is None else len(v)])
            print(*k, status, flush=True)
            if v is None:
                continue
            if k[-1] == "aggTrades":
                v.to_csv(P / "unfi_ticks.csv.gz", index=False)
            else:
                slices.append(v)
    pd.DataFrame(
        sorted(result), columns=["symbol", "date", "type", "url", "sha256", "status", "kept"]
    ).to_csv(P / "archive_sources.csv", index=False)
    if slices:
        pd.concat(slices).sort_values(["timestamp", "symbol", "percentage"]).to_csv(
            P / "depth.csv.gz", index=False
        )
