"""Reconstruct the OKX public 400-level order books, last update at or before order."""

from concurrent.futures import ThreadPoolExecutor, as_completed
import argparse
import hashlib
import json
import subprocess
import tempfile
import time
import pandas as pd
import numpy as np
import requests
from common import ROOT, CACHE, SRC, MAJORS, digest, ms, csv, cache_bytes
from venue_trades import chunks, kind_name, TIMES
from venue_sources import DAYS

D = CACHE / "depth"
D.mkdir(parents=True, exist_ok=True)
BASE = "https://static.okx.com/cdn/okx/match/orderbook/pro/L2/400lv/daily"
HEADER = "time_ms quote_ms valid sign level price size orders".split()
META = "events snapshots first last edits cuts crossed not400 longest_ms gaps_gt_1s".split()


def ok_signals(venue="okx"):
    rows = []
    for day in DAYS:
        returns = {}
        for s in MAJORS:
            z = np.load(chunks(kind_name(venue, s, False, day))[0])["bars"]
            assert (z[1345:1380, 4] > 0).all()
            returns[s] = z[1379, 3] / z[1349, 3] - 1
        selected = max(returns, key=lambda b: abs(returns[b]))
        rows.append(
            dict(
                date=day,
                asset=selected,
                side=1 if returns[selected] > 0 else -1,
                signal=abs(returns[selected]) >= 0.006,
                **returns,
            )
        )
    return pd.DataFrame(rows)


def compile_tool():
    p = ROOT / "depth.cpp"
    binary = D / ("depth_" + digest(p)[:12])
    if not binary.exists():
        subprocess.run(
            ["g++", "-O3", "-std=c++17", "-Wall", "-Wextra", str(p), "-o", str(binary)],
            check=True,
        )
    return binary


def snapshots(row, binary):
    d = row.date
    s = row.asset
    pair = s + "-USDT-SWAP"
    day = d.replace("-", "")
    u = f"{BASE}/{day}/{pair}-L2orderbook-400lv-{d}.tar.gz"
    stem = s + "_" + d
    data = D / (stem + ".csv.gz")
    meta = D / (stem + ".json")
    parser = digest(ROOT / "depth.cpp")
    if meta.exists() and data.exists():
        record = json.loads(meta.read_bytes())
        if record["parser"] == parser and digest(data) == record["levels"]:
            return record, pd.read_csv(data)
    targets = [
        ms(d) + 54000000 + 60000 * i + delay for i in TIMES for delay in [0, 500, 2000]
    ]
    sha = hashlib.sha256()
    size = 0
    with tempfile.TemporaryFile(dir=D) as out, tempfile.TemporaryFile(dir=D) as errors:
        args = [str(binary), pair, *map(str, targets)]
        with requests.get(u, stream=True, timeout=(25, 180)) as res:
            res.raise_for_status()
            with subprocess.Popen(
                ["tar", "-xzOf", "-"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=errors,
            ) as tar:
                with subprocess.Popen(
                    args, stdin=tar.stdout, stdout=out, stderr=errors
                ) as reader:
                    tar.stdout.close()
                    try:
                        for chunk in res.iter_content(2**19):
                            size += len(chunk)
                            sha.update(chunk)
                            tar.stdin.write(chunk)
                        tar.stdin.close()
                    except BrokenPipeError:
                        errors.seek(0)
                        raise ValueError(
                            errors.read()[-460:].decode(errors="replace")
                        ) from None
                    status = (tar.wait(), reader.wait())
            if res.headers.get("Content-Length"):
                assert int(res.headers["Content-Length"]) == size
        errors.seek(0)
        report = errors.read().decode()
        if status != (0, 0):
            raise ValueError((status, report[-300:]))
        values = dict(zip(META, map(int, report.split()), strict=True))
        out.seek(0)
        z = pd.read_csv(out, header=None, names=HEADER)
    assert sorted(z.time_ms.unique()) == sorted(targets)
    assert (
        (z.quote_ms <= z.time_ms).all()
        and (z.price > 0).all()
        and (z["size"] > 0).all()
    )
    z["asset"] = s
    z["date"] = d
    z["intended"] = row.side
    z["offset"] = (z.time_ms - ms(d) - 54000000) // 60000
    z["delay"] = z.time_ms % 60000
    z["direction"] = np.where(z.offset <= 6, row.side, -row.side)
    csv(z, data.name, D)
    record = dict(
        date=d,
        asset=s,
        url=u,
        bytes=size,
        sha256=sha.hexdigest(),
        parser=parser,
        levels=digest(data),
        **values,
    )
    cache_bytes(meta, (json.dumps(record, sort_keys=True) + "\n").encode())
    return record, z


def one(row, binary):
    for k in range(4):
        try:
            return snapshots(row, binary)
        except (OSError, requests.RequestException) as e:
            if k == 3:
                raise
            print("retry", row.date, str(e)[:114], flush=True)
            time.sleep(5 + 3 * k)


def measure(frame):
    out = []
    for time_ms, w in frame.groupby("time_ms"):
        r = w.iloc[0]
        side = r.direction
        p = json.loads((SRC / f"okx_{r.asset}_contract.json").read_bytes())
        unit = float(p["ctVal"])
        book = w[w.sign == side].sort_values("level")
        bid = w.loc[w.sign == -1, "price"].max()
        ask = w.loc[w.sign == 1, "price"].min()
        mid = (bid + ask) / 2
        px = book.price.to_numpy()
        q = book["size"].to_numpy() * unit
        agg = q.cumsum()
        z = dict(
            asset=r.asset,
            date=r.date,
            direction=side,
            offset=r.offset,
            delay=r.delay,
            time_ms=time_ms,
            quote_ms=r.quote_ms,
            age=time_ms - r.quote_ms,
            bid=bid,
            ask=ask,
            spread_bp=10000 * (ask - bid) / mid,
            levels=len(book),
            valid=r.valid,
            top_usd=px[0] * q[0],
            five_usd=px[:5] @ q[:5],
            all_usd=px @ q,
        )
        for dollars in [600, 1200, 6000]:
            desired = dollars / mid
            take = np.minimum(q, np.maximum(0, desired - (agg - q)))
            if agg[-1] < desired:
                value = np.nan
            else:
                value = side * (px @ take / dollars - 1) * 10000
            z["cost_" + str(dollars)] = value
        out.append(z)
    return pd.DataFrame(out)


def collect(workers, days=None):
    rows = ok_signals()
    trade = rows[rows.signal]
    if days:
        trade = trade[trade.date.isin(days)]
    print(trade.to_string(index=False), flush=True)
    binary = compile_tool()
    rec = []
    depth = []
    clock = time.monotonic()
    with ThreadPoolExecutor(workers) as pool:
        todo = {
            pool.submit(one, r, binary): r
            for r in trade.sort_values(
                ["date"], key=lambda x: x.ne("2026-12-04")
            ).itertuples()
        }
        for f in as_completed(todo):
            try:
                meta, x = f.result()
                rec.append(meta)
                depth.append(x)
                print(
                    meta["date"],
                    meta["asset"],
                    meta["events"],
                    meta["crossed"],
                    meta["not400"],
                    meta["longest_ms"],
                    round(time.monotonic() - clock, 2),
                    flush=True,
                )
            except Exception as e:
                print("failed", todo[f].date, repr(e)[:400], flush=True)
    if len(rec) != len(trade):
        raise RuntimeError("depth missing")
    z = pd.concat(depth).sort_values(["time_ms", "sign", "level"])
    quality = measure(z)
    print(
        quality[["spread_bp", "age", "top_usd", "cost_600", "cost_1200"]]
        .describe()
        .round(5),
        flush=True,
    )
    if not days:
        csv(pd.DataFrame(rec).sort_values("date"), "okx_depth.csv", SRC)
        csv(quality, "okx_quotes.csv.gz")
        csv(z[z.level <= 10], "okx_top10.csv.gz")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--days", nargs="*")
    a = p.parse_args()
    collect(a.workers, a.days)
