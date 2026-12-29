"""Derive passive fill bounds from first-of-month public book and aggressor samples."""

from __future__ import annotations

import json
import sys
import time
import shutil
import tempfile
from pathlib import Path
import numpy as np
from quotes import (
    ROOT,
    V1,
    CACHE,
    FREE,
    OUT,
    D0,
    DELAYS,
    get,
    targets,
    arrays,
    sha,
    compile_tool,
    runscan,
    fetch,
    epoch_ms,
    stem,
)

sys.path.insert(0, str(V1))
from panel import calendar  # noqa:E402
from replay import resolve_rules  # noqa:E402

FIELD = CACHE / "queue"
AT2 = DELAYS.tolist().index(2000)
BASE = 60_000_000


def table():
    z, r = calendar()
    step = resolve_rules()
    w = z.loc[z["rank"] > 0]
    assert len(w) == r.size
    rows = {
        (int(v.day), v.pair): (int(v.rank), v.Index, float(step[v.Index, 0]))
        for v in w.itertuples()
    }
    assert len(rows) == len(w)
    return rows


def snapshots(d, a, decision, step):
    """Timestamp order matters. Columns alternate between buys and sells."""
    t = epoch_ms(d) * 1000 + np.arange(1440) * BASE
    now = a[:, AT2]
    age = t + 900000 - decision[:, 0]
    current = t + 2_000_000 - now[:, 0]
    assert (
        (age >= 0).all()
        and (current >= 0).all()
        and (t + 900000 >= decision[:, 1]).all()
    )
    valid = (age <= 5.0e6) & (current <= 5.0e6)

    def both(z):
        return np.repeat(z, 2)

    px = decision[:, [2, 4]].ravel()
    top = now[:, [2, 4]].ravel()
    opposite = now[:, [4, 2]].ravel()
    size = now[:, [3, 5]].ravel()
    side = np.tile([1, -1], 1440)
    # A resting order joining behind a different price cannot see queue size.
    # Require trades through in this case.
    reject = (side * (px - opposite) >= 0) & both(valid)
    front = np.where(px == top, size, np.where(side * (px - top) > 0, 0.0, np.inf))
    ticket = np.column_stack(
        [np.where(both(valid) & ~reject, px, 0.0), front, np.full(2880, step)]
    )
    return ticket, both(valid), reject, px


def files(d, s):
    root = FIELD / f"{d}_{s}"
    return root.with_suffix(".npz"), root.with_suffix(".json")


def measure(provider, d, s, group, rank, step, record):
    data, meta = files(d, s)
    stamp = sha(ROOT / "queuescan.cpp")
    if meta.exists() and data.exists():
        r = json.loads(meta.read_text())
        if (
            stamp == r["parser"]
            and r["snapshot"] == record["derived"]
            and r["parsed"] == sha(data)
            and r["step"] == step
        ):
            return r
    a, y = arrays(stem(provider, d, s).with_suffix(".zst"))
    req, ok, reject, _ = snapshots(d, a, y, step)
    url = FREE + f"trades/{d:%Y/%m/%d}/{s}.csv.gz"
    access = V1 / "cache/book" / f"{d}_{s}_trades.csv.gz"
    with tempfile.TemporaryDirectory(dir=CACHE) as temp:
        raw, dg, size = fetch(url, Path(temp), False, access)
        plan = Path(temp) / "agenda.bin"
        req.astype("<f8").tofile(plan)
        result = runscan(compile_tool("queuescan"), raw, [epoch_ms(d), plan], True)
    fields = dict(
        zip(
            ["records", "outside", "reversed", "invalid"],
            map(int, result.stderr.split()),
            strict=True,
        )
    )
    z = np.frombuffer(result.stdout, dtype="<f8").reshape(2880, 4)
    assert (z[~ok | reject] == 0).all()
    assert (z[:, 2:] < BASE).all() and np.all(z >= 0)
    np.savez_compressed(data, flow=z)
    r = dict(
        provider=provider,
        day=str(d),
        symbol=s,
        group=group,
        rank=rank,
        step=step,
        url=url,
        bytes=size,
        sha256=dg,
        parser=stamp,
        snapshot=record["derived"],
        parsed=sha(data),
        **fields,
        valid=int(ok.sum()),
        post_rejected=int(reject.sum()),
        first=int((z[:, 2] > 0).sum()),
    )
    meta.write_text(json.dumps(r))
    return r


def run():
    FIELD.mkdir(exist_ok=True, parents=True)
    OUT.mkdir(exist_ok=True, parents=True)
    rows = table()
    scanner = compile_tool("bookscan")
    fails = []
    for p in ("rank", "td"):
        for i, (d, s, group) in enumerate(targets(p)):
            if shutil.disk_usage(CACHE).free < 1000000000:
                raise OSError("reserve disk")
            rank, _, step = rows[((d - D0).days, s)]
            assert (
                p == "rank" and group == rank or p == "td" and rank <= 2
            ) and step > 0
            start = time.monotonic()
            try:
                for attempt in range(3):
                    try:
                        rec = get(p, d, s, group, scanner)
                        q = measure(p, d, s, group, rank, step, rec)
                        break
                    except ValueError as exc:
                        # CRC, short reads and truncated lines fail closed.
                        # Each retry creates a fresh temporary archive.
                        if attempt == 2:
                            raise
                        print(
                            "rescan", p, d, s, attempt + 1, repr(exc)[:96], flush=True
                        )
                        time.sleep(2 ** (attempt + 1))
            except (OSError, ValueError) as e:
                fails.append([p, d, s, str(e)])
                print("error", fails[-1], flush=True)
                if len(fails) >= 5:
                    raise
                continue
            if time.monotonic() - start > 0.3 or i % 20 == 0:
                print(
                    p,
                    i + 1,
                    d,
                    s,
                    q["records"],
                    q["valid"],
                    q["first"],
                    round(time.monotonic() - start, 1),
                    flush=True,
                )
    print("failures", fails, flush=True)
    if fails:
        raise SystemExit(1)


if __name__ == "__main__":
    run()
