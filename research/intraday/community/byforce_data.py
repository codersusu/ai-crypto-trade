"""Fetch only the 21 public month-open samples after the Bybit feed change."""

from __future__ import annotations

from pathlib import Path
from datetime import date
import gzip
import json
import tempfile
import csv
from quotes import fetch, targets, sha, epoch_ms
from public_data import SRC
from byforce_feed import OUT

ROOT = OUT / "archives"
BASE = "https://datasets.tardis.dev/v1/bybit/liquidations/"
DAYS = sorted(
    {d for d, s, _ in targets("td") if date(2025, 3, 1) <= d < date(2026, 12, 1)}
)
assert len(DAYS) == 21 and all(d.day == 1 for d in DAYS)
FEATURES = ["symbol", "timestamp", "local_timestamp", "price", "amount", "side"]


def archive(day):
    ROOT.mkdir(exist_ok=True, parents=True)
    tag = day.strftime("%Y/%m/%d")
    url = f"{BASE}{tag}/PERPETUALS.csv.gz"
    file = ROOT / (str(day) + ".csv.gz")
    info = file.with_suffix(".json")
    if info.exists():
        r = json.loads(info.read_text())
        assert r["url"] == url and sha(file) == r["digest"]
        return r
    with tempfile.TemporaryDirectory(dir=ROOT) as folder:
        path, dg, size = fetch(url, Path(folder), checksum=False)
        not_today = invalid = total = 0
        start = epoch_ms(day) * 1000
        with gzip.open(path, "rt") as f:
            rows = csv.DictReader(f)
            assert all(k in rows.fieldnames for k in FEATURES)
            for x in rows:
                assert x["exchange"] == "bybit"
                rx = int(x["local_timestamp"])
                not_today += int(not start <= rx < start + 86_400_000_000)
                invalid += int(
                    not (
                        x["side"] in ("buy", "sell")
                        and float(x["price"]) > 0
                        and float(x["amount"]) > 0
                        and int(x["timestamp"]) > 0
                    )
                )
                total += 1
        assert total > 0
        rec = dict(
            day=str(day),
            url=url,
            digest=dg,
            bytes=size,
            records=total,
            invalid=invalid,
            outside=not_today,
        )
        path.replace(file)
        info.write_text(json.dumps(rec))
        return rec


def run():
    data = []
    for day in DAYS:
        r = archive(day)
        data.append(r)
        print(day, r["records"], r["outside"], r["invalid"], flush=True)
    with (SRC / "byforce_archives.csv").open("w") as f:
        out = csv.DictWriter(f, fieldnames=data[0].keys(), lineterminator="\n")
        out.writeheader()
        out.writerows(data)


if __name__ == "__main__":
    run()
