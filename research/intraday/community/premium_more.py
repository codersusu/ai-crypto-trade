"""Supplementary read-only REST observations at two premium intervals."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import json
from premium_clock import (
    LAST,
    BLOCK,
    ROOT,
    SYMBOLS,
    fetch,
    now,
    store,
    wait_until,
    milliseconds,
)

DEST = ROOT / "cache" / "premium_extra"
FIRST = milliseconds("2026-12-29T18:15:00+00:00")
TIMES = tuple(range(FIRST, LAST + 1, BLOCK))
SCHEDULE = {
    1000 * x: i
    for i, times in [(1, (3, 13, 24, 38, 54, 72)), (5, (16, 30, 45))]
    for x in times
}
assert len(TIMES) == 22 and len(SCHEDULE) == 9


def collect():
    if now() >= LAST + max(SCHEDULE):
        raise SystemExit("Window closed. Use the published results.")
    DEST.mkdir(exist_ok=True, parents=True)
    file = DEST / f"part_{now()}.jsonl"
    with file.open("x") as out, ThreadPoolExecutor(max_workers=5) as pool:
        for t in TIMES:
            if t + max(SCHEDULE) < now():
                continue
            for dt, interval in sorted(SCHEDULE.items()):
                if now() > t + dt + 500:
                    continue
                wait_until(t + dt)
                jobs = [pool.submit(fetch, s, t, dt, interval) for s in SYMBOLS]
                for job in as_completed(jobs):
                    r = job.result()
                    store(out, "sample" + str(interval), r)
                    if r["status"] in ("418", "403", "429", "451"):
                        return
            print(
                datetime.fromtimestamp(t / 1000, timezone.utc).isoformat(),
                file.stat().st_size,
                flush=True,
            )


def read():
    for path in sorted(DEST.glob("part_*.jsonl")):
        for line in path.read_text().splitlines():
            item = json.loads(line)
            yield int(item["kind"][-1]), item["value"]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--collect", action="store_true", required=True)
    cli.parse_args()
    collect()
