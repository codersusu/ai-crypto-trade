"""Download verified daily USD-M prints and retain small, execution-specific windows."""

from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import argparse
import io
import json
import shutil
import tempfile
import time
import subprocess
import zipfile
import hashlib
import numpy as np
import pandas as pd
import zstandard as zstd
from common import CACHE, SRC, ROOT, csv, get, cache_bytes, ms, digest
from opportunities import raw
from vision import BASE
from sim import when

P = CACHE / "prints"
P.mkdir(exist_ok=True)
LIMIT = 500000
PRINT = np.dtype([("offset", "<i4"), ("price", "<f8"), ("qty", "<f8")])
BAR_LENGTH = 1440 * 9 * 8
PARSER = digest(ROOT / "prints.cpp")
FIELDS = "rows invalid pre post lost_ids jumps backward duplicates reversed first_id last_id longest_ms kept".split()
WCOL = "minute sign usd0 usd500 usd2000 qty500 n500".split()


def tool():
    binary = CACHE / ("prints_" + PARSER[:12])
    if not binary.exists():
        subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-O3",
                "-Wall",
                "-Wextra",
                str(ROOT / "prints.cpp"),
                "-o",
                str(binary),
            ],
            check=True,
        )
    return binary


def paths(row):
    stem = f"{row.asset}_{row.date}"
    return P / (stem + ".json"), P / (stem + ".zst")


def unpack(path):
    raw = zstd.ZstdDecompressor().decompress(path.read_bytes())
    ticks = np.frombuffer(raw[:-BAR_LENGTH], PRINT)
    bars = np.frombuffer(raw[-BAR_LENGTH:], "<f8").reshape(1440, 9)
    return ticks, bars


def single(row, binary):
    record, cache = paths(row)
    if record.exists() and cache.exists():
        j = json.loads(record.read_text())
        if (
            j.get("parser") == PARSER
            and j.get("limit") == LIMIT
            and j["parsed"] == digest(cache)
        ):
            return j
    s = row.asset + "USDT"
    tag = row.date
    name = s + "-trades-" + tag + ".zip"
    url = BASE + "futures/um/daily/trades/" + s + "/" + name
    path = CACHE / name
    expected = get(url + ".CHECKSUM", attempts=7).decode().split()[0]
    content = path.read_bytes() if path.exists() else get(url, timeout=140, attempts=6)
    if hashlib.sha256(content).hexdigest() != expected:
        raise IOError(("checksum", url))
    start = ms(tag)
    stamp = when(row.t)
    with (
        zipfile.ZipFile(io.BytesIO(content)) as archive,
        tempfile.TemporaryDirectory(dir=CACHE) as d,
    ):
        assert len(archive.namelist()) == 1
        output = Path(d) / "extract"
        with (
            archive.open(archive.namelist()[0]) as z,
            subprocess.Popen(
                [
                    str(binary),
                    str(start),
                    str(stamp),
                    str(row.side),
                    str(LIMIT),
                    str(output),
                ],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
            ) as proc,
        ):
            shutil.copyfileobj(z, proc.stdin, 1024 * 1024)
            proc.stdin.close()
            lines = proc.stdout.read().decode().splitlines()
            if proc.wait() != 0:
                raise ValueError((url, proc.returncode))
        assert len(lines) == 12
        summary = dict(zip(FIELDS, map(int, lines[0].split()), strict=True))
        windows = [
            dict(zip(WCOL, map(float, a.split()), strict=True)) for a in lines[1:]
        ]
        assert output.stat().st_size == summary["kept"] * PRINT.itemsize + BAR_LENGTH
        comp = zstd.ZstdCompressor(level=7).compress(output.read_bytes())
        cache_bytes(cache, comp)
    j = dict(
        asset=row.asset,
        date=tag,
        side=int(row.side),
        t=int(row.t),
        url=url,
        bytes=len(content),
        sha256=expected,
        parsed=digest(cache),
        limit=LIMIT,
        parser=PARSER,
        **summary,
        windows=windows,
    )
    cache_bytes(record, (json.dumps(j, sort_keys=True) + "\n").encode())
    return j


def fetch(signals, workers=3, write=True):
    binary = tool()
    start = time.monotonic()
    rs = []
    failed = []
    with ThreadPoolExecutor(workers) as pool:
        tasks = {pool.submit(single, r, binary): r for r in signals.itertuples()}
        for f in as_completed(tasks):
            r = tasks[f]
            try:
                result = f.result()
                rs.append(result)
                if len(rs) % 20 == 0 or len(rs) <= 3:
                    print(
                        "downloaded",
                        len(rs),
                        len(signals),
                        r.date,
                        result["rows"],
                        result["kept"],
                        round(time.monotonic() - start, 1),
                        round(shutil.disk_usage(CACHE).free / 1e9, 2),
                        flush=True,
                    )
            except Exception as e:
                print("failed", r.date, r.asset, repr(e)[:190], flush=True)
                failed.append(r.date)
    if failed:
        raise IOError(("check incomplete", failed))
    windows = []
    summary = []
    for j in sorted(rs, key=lambda r: r["date"]):
        for v in j.pop("windows"):
            windows.append(dict(asset=j["asset"], date=j["date"], **v))
        summary.append(j)
    x = pd.DataFrame(summary)
    if write:
        csv(x, "prints.csv.gz", SRC)
        csv(windows, "print_windows.csv.gz", SRC)
    print(
        "summary",
        len(x),
        int(x.rows.sum()),
        int(x.bytes.sum()),
        int(x.kept.sum()),
        x[FIELDS[1:9]].sum().to_dict(),
        flush=True,
    )
    return x


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--dates", nargs="*")
    a = p.parse_args()
    x = raw()
    if a.dates:
        x = x[x.date.isin(a.dates)]
    fetch(x, a.workers, not a.dates)
