"""Optional shared archive loader. Run the originally specified USDT functions in sequence."""

from __future__ import annotations

import argparse
import gc
import hashlib
import time

from execution import grid, DAY
from quotes import ANCHORS, D0, D1
from market import load
import cascade_replay
import grid_replay
import level_replay
import pivot_charts
import post_replay
import repair_replay
import stake

STEPS = ("cascade", "chart", "level", "post", "grid", "stake", "repair")


def signature(m):
    # Guard the memory reused across families, including buffers passed to C++.
    return tuple(
        hashlib.sha256(memoryview(x)).digest()
        for x in (m.seconds, m.bars, m.marks, m.interest, m.profile, m.moments)
    )


def run(sym, steps):
    assert sym in ANCHORS and len(set(steps)) == len(steps)
    if "repair" in steps and steps[-1] != "repair":
        raise ValueError(
            "The corrected tape must be isolated as the last sensitivity test."
        )
    start = time.monotonic()
    c = sym[:3]
    m = load(sym, collect_seconds=True, rebuild=False)
    assert m.days == (D1 - D0).days and m.seconds.shape == (m.days * DAY, 5)
    before = signature(m)
    print(sym, "loaded", round(time.monotonic() - start), flush=True)
    for name in steps:
        if name == "cascade":
            cascade_replay.evaluate(c, m, cascade_replay.read())
        elif name == "chart":
            pivot_charts.run(sym, market=m)
        elif name == "grid":
            grid_replay.replay(m, grid(m), "USDT", c, D1, False)
        elif name == "level":
            level_replay.single(sym, False, market=m)
        elif name == "post":
            post_replay.single(sym, False, market=m)
        elif name == "stake":
            stake.run(sym, market=m)
        elif name == "repair":
            repair_replay.run(sym, market=m)
        else:
            raise ValueError(name)
        if name != "repair":
            assert before == signature(m), name
        print(sym, name, "checked", round(time.monotonic() - start), flush=True)
        gc.collect()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("symbol", choices=ANCHORS)
    cli.add_argument("steps", nargs="+", choices=STEPS)
    args = cli.parse_args()
    run(args.symbol, args.steps)
