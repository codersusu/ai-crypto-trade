"""Reacquire the exact public archives listed in b7612b7. Keep NY hours only.

The input snapshot can be ~85 GB. Stream each verified ZIP through the
previous parser. No changes inside the sibling research directory. No need
to retain the original compressed archives, the work products contain hashes.
"""

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
import time
import zlib
import struct
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
import pandas as pd
import requests
import zstandard as zstd
from common import CACHE, SRC, OLD, T, MAJORS, csv, digest, cache_bytes, ms, minute

sys.path.insert(0, str(OLD))
from tape import compress, restore  # noqa: E402

FOLDER = CACHE / "legacy"
FOLDER.mkdir(exist_ok=True, parents=True)
PROGRAM = OLD / "tapescan.cpp"
HOURS = 490 * 60


def compiler():
    tool = FOLDER / ("decode_" + digest(PROGRAM)[:12])
    if not tool.exists():
        subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-O3",
                "-Wall",
                "-Wextra",
                str(PROGRAM),
                "-o",
                str(tool),
            ],
            check=True,
        )
    return tool


def stream_zip(row, output):
    """Stream sole raw deflate member. Accept only the previously hashed bytes."""
    if not row.url.startswith("https://data.binance.vision/data/futures/um/"):
        raise ValueError(row.url)
    sha = hashlib.sha256()
    size = 0
    with requests.get(row.url, timeout=(25, 180), stream=True) as resp:
        resp.raise_for_status()
        stream = resp.iter_content(chunk_size=2**19)
        first = next(stream)
        if first[:4] != b"PK\x03\x04" or first[8:10] != b"\x08\x00":
            raise IOError(("unexpected archive", row.url))
        off = 30 + sum(struct.unpack_from("<HH", first, 26))
        z = zlib.decompressobj(-15)
        sha.update(first)
        size += len(first)
        output.write(z.decompress(first[off:]))
        for data in stream:
            sha.update(data)
            size += len(data)
            if not z.eof:
                output.write(z.decompress(data))
        output.write(z.flush())
        if size != row.bytes or sha.hexdigest() != row.sha256 or not z.eof:
            raise IOError(("source changed", row.url, size))
    return size


def read(row, binary):
    first = ms(row.period)
    days = 1 if len(row.period) == 10 else pd.Period(row.period).days_in_month
    with tempfile.TemporaryFile(dir=FOLDER) as raw:
        with subprocess.Popen(
            [str(binary), str(first), str(days)],
            stdin=subprocess.PIPE,
            stdout=raw,
            stderr=subprocess.PIPE,
        ) as p:
            stream_zip(row, p.stdin)
            p.stdin.close()
            result = p.stderr.read()
            if p.wait() != 0:
                raise ValueError((row.url, result[:128]))
        output = list(map(int, result.split()))
        assert (
            output[0] == row.rows
            and output[1] == row.invalid
            and output[2] == row.pre
            and output[3] == row.post
        )
        raw.seek(0)
        data = np.fromfile(raw, dtype="<i4", count=days * 86400 * 5).reshape(-1, 5)
    return data


def paths(asset, tag):
    name = f"{asset}_{tag}"
    return FOLDER / (name + ".json"), FOLDER / (name + ".zst")


def process(asset, tag, archives, binary, days):
    meta, file = paths(asset, tag)
    if meta.exists() and file.exists():
        row = json.loads(meta.read_bytes())
        if row["parser"] == digest(PROGRAM) and digest(file) == row["sha256"]:
            return row
    chunks = []
    for src in archives.itertuples():
        for i in range(5):
            try:
                chunks.append(read(src, binary))
                break
            except (OSError, ValueError, requests.RequestException) as e:
                if i == 4:
                    raise
                print("retry", asset, src.period, i, str(e)[:95], flush=True)
                time.sleep(2**i)
    x = chunks[0] if len(chunks) == 1 else np.concatenate(chunks)
    assert len(x) == pd.Period(tag).days_in_month * 86400
    full = zstd.ZstdCompressor(level=5).compress(compress(x))
    checksum = hashlib.sha256(full).hexdigest()
    prior = OLD / "cache/tape" / (asset + "USDT_" + tag + ".json")
    compared = False
    if prior.is_file():
        before = json.loads(prior.read_bytes())
        if before["parser"] == digest(PROGRAM):
            compared = True
            if before["sec"] != checksum:
                raise IOError(("seconds divergent", asset, tag))
    # The release also preserves the whole-second digest so a clean clone
    # can compare it even without the previous round's local working cache.
    baseline = SRC / "legacy_seconds.csv"
    if baseline.is_file():
        saved = pd.read_csv(baseline)
        official = saved.loc[(saved.asset == asset) & (saved.month == tag), "whole"]
        if len(official) and official.item() != checksum:
            raise IOError(("released second digest mismatch", asset, tag))
    s0 = minute(tag)
    kept = np.concatenate([x[(t - s0) * 60 : (t - s0) * 60 + HOURS] for t in days.t])
    assert len(kept) == len(days) * HOURS
    # Old codec checks for whole UTC days. Pad *storage* only and trim on read.
    storage = np.pad(kept, ((0, -len(kept) % 86400), (0, 0)))
    out = zstd.ZstdCompressor(level=7).compress(compress(storage))
    assert np.array_equal(storage, restore(zstd.ZstdDecompressor().decompress(out)))
    cache_bytes(file, out)
    result = dict(
        asset=asset,
        month=tag,
        days=len(days),
        files=len(archives),
        input_bytes=int(archives.bytes.sum()),
        prints=int(archives.rows.sum()),
        seconds=len(x),
        retained=len(kept),
        parser=digest(PROGRAM),
        previous_cache=compared,
        whole=checksum,
        sha256=digest(file),
        output=len(out),
    )
    cache_bytes(meta, (json.dumps(result, sort_keys=True) + "\n").encode())
    return result


def clock():
    x = pd.read_csv(T / "calendar.csv.gz")
    return x[(x.date >= "2021-01-01") & (x.date < "2026-12-01") & x.weekday].copy()


def read_month(s, tag):
    j, f = paths(s, tag)
    record = json.loads(j.read_bytes())
    assert digest(f) == record["sha256"]
    return restore(zstd.ZstdDecompressor().decompress(f.read_bytes()))[
        : record["retained"]
    ].reshape(record["days"], HOURS, 5)


def collect(workers, part, asset):
    start = time.monotonic()
    inputs = []
    info = []
    tasks = {}
    failed = []
    binary = compiler()
    dates = clock()
    for s in MAJORS:
        x = pd.read_csv(OLD / "sources" / (s.lower() + "_aggregates.csv"))
        for month, files in x.groupby(x.period.str[:7]):
            if part and month not in part:
                continue
            if asset and s != asset:
                continue
            block = dates[dates.date.str.startswith(month)]
            inputs.append((s, month, files, binary, block))
    inputs.sort(key=lambda t: (t[1], t[0]), reverse=True)
    with ThreadPoolExecutor(workers) as pool:
        for unit in inputs:
            tasks[pool.submit(process, *unit)] = unit[:2]
        for task in as_completed(tasks):
            try:
                r = task.result()
                info.append(r)
                print(
                    len(info),
                    r["asset"],
                    r["month"],
                    r["prints"],
                    r["previous_cache"],
                    r["output"],
                    round(time.monotonic() - start, 1),
                    flush=True,
                )
            except Exception as e:
                failed.append(tasks[task])
                print("failed", tasks[task], repr(e)[:185], flush=True)
    if failed:
        raise RuntimeError(failed)
    if not part and not asset:
        csv(
            pd.DataFrame(info).sort_values(["asset", "month"]),
            "legacy_seconds.csv",
            SRC,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--months", nargs="*")
    p.add_argument("--asset", choices=MAJORS)
    a = p.parse_args()
    collect(a.workers, a.months, a.asset)
