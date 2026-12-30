"""Fetch only the 343 asset-days needed to replace V5 opens with tape VWAP."""

from concurrent.futures import ThreadPoolExecutor, as_completed
import tempfile
import hashlib
import subprocess
import json
import time
import zlib
import argparse

import numpy as np
import pandas as pd
import requests
import zstandard as zstd

from common import T, CACHE, ROOT, SRC, OLD, csv, digest, ms, cache_bytes
from sim import when
from prints import PRINT

FOLDER = CACHE / "bywindow"
FOLDER.mkdir(exist_ok=True)
CPP = ROOT / "bywindow.cpp"
CODE = digest(CPP)
N = 1440 * 6 * 8


def program():
    p = FOLDER / ("decode_" + CODE[:12])
    if not p.exists():
        subprocess.run(
            ["g++", "-std=c++17", "-O3", "-Wall", "-Wextra", str(CPP), "-o", str(p)],
            check=True,
        )
    return p


def files(d):
    suffix = d.asset + "_" + d.date
    return FOLDER / (suffix + ".json"), FOLDER / (suffix + ".zst")


def read(p):
    data = zstd.ZstdDecompressor().decompress(p.read_bytes())
    return np.frombuffer(data[:N], dtype="<f8").reshape(1440, 6), np.frombuffer(
        data[N:], dtype=PRINT
    )


def request(d, exe, url):
    context = hashlib.sha256()
    size = 0
    decode = zlib.decompressobj(wbits=31)
    with tempfile.TemporaryFile(dir=FOLDER) as spool:
        args = [
            str(exe),
            d.asset + "USDT",
            str(ms(d.date)),
            str(when(d.t)),
            str(d.side),
        ]
        with requests.get(url, timeout=(20, 120), stream=True) as resp:
            resp.raise_for_status()
            with subprocess.Popen(
                args, stdin=subprocess.PIPE, stdout=spool, stderr=subprocess.PIPE
            ) as runner:
                try:
                    for part in resp.iter_content(256 * 1024):
                        size += len(part)
                        context.update(part)
                        runner.stdin.write(decode.decompress(part))
                    runner.stdin.write(decode.flush())
                    assert decode.eof and not decode.unused_data
                except BrokenPipeError as error:
                    raise RuntimeError(runner.stderr.read()[:512]) from error
                finally:
                    try:
                        runner.stdin.close()
                    except BrokenPipeError:
                        pass
                runner.wait()
                info = runner.stderr.read().decode()
                if runner.returncode:
                    raise RuntimeError(info)
        spool.seek(0)
        data = spool.read()
    return data, info, context.hexdigest(), size


def retrieve(d, exe, old):
    j, p = files(d)
    if j.is_file() and p.is_file():
        prior = json.loads(j.read_bytes())
        if (
            prior["parser"] == CODE
            and prior["sha_out"] == digest(p)
            and prior["side"] == d.side
        ):
            return prior
    symbol = d.asset + "USDT"
    url = (
        "https://public.bybit.com/trading/" + symbol + "/" + symbol + d.date + ".csv.gz"
    )
    for retry in range(5):
        try:
            buf, info, sha, size = request(d, exe, url)
            break
        except (OSError, zlib.error, requests.RequestException, AssertionError):
            if retry == 4:
                raise
            time.sleep(2 ** (retry + 1))
    row = dict(
        zip(
            ["records", "rpi", "pre", "post", "tagged", "kept"],
            map(int, info.split()),
            strict=True,
        )
    )
    assert len(buf) == N + row["kept"] * PRINT.itemsize and row["kept"] > 0
    if url in old:
        assert old[url] == sha, (url, "archive changed")
    cache_bytes(p, zstd.ZstdCompressor(level=7).compress(buf))
    record = dict(
        asset=d.asset,
        date=d.date,
        side=d.side,
        t=d.t,
        url=url,
        old_file=url in old,
        sha256=sha,
        bytes=size,
        parser=CODE,
        sha_out=digest(p),
        **row,
    )
    cache_bytes(j, json.dumps(record, sort_keys=True).encode())
    return record


def days():
    z = pd.read_csv(T / "bybit_trades.csv.gz")
    z = z[(z.period == "overlap") & (z["case"] == "base")][
        ["date", "asset", "t", "side"]
    ].drop_duplicates()
    assert len(z) == 343 and not z.duplicated(["date", "asset"]).any()
    return z.sort_values(["date", "asset"], ascending=[False, True]).reset_index(
        drop=True
    )


def collect(z, workers):
    exe = program()
    old = (
        pd.read_csv(OLD / "sources" / "bybit_trades.csv.gz")
        .set_index("url")
        .sha256.to_dict()
    )
    failures = []
    out = []
    with ThreadPoolExecutor(workers) as pool:
        tasks = {pool.submit(retrieve, d, exe, old): d.date for d in z.itertuples()}
        for i, x in enumerate(as_completed(tasks), 1):
            try:
                line = x.result()
                out.append(line)
                print(
                    i,
                    line["asset"],
                    line["date"],
                    line["records"],
                    line["kept"],
                    flush=True,
                )
            except Exception as e:
                failures.append(tasks[x])
                print("failed", tasks[x], e, flush=True)
    if failures:
        raise ValueError(failures)
    if len(z) == 343:
        csv(
            pd.DataFrame(out).sort_values(["date", "asset"]), "bybit_window.csv.gz", SRC
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--smoke", type=int)
    args = p.parse_args()
    side = days()
    collect(side.head(args.smoke) if args.smoke else side, args.workers)
