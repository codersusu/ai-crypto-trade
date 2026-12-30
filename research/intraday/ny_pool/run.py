"""Replay the released evidence offline. No network or raw data lake is needed."""

import argparse
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
INDEPENDENT = [
    "basket.py",
    "study.py",
    "cash_check.py",
    "breakdown.py",
    "uncertainty.py",
    "controls.py",
    "increment.py",
    "budget.py",
    "anomalies.py",
    "orderbook.py",
    "later.py",
    "short_tape.py",
    "short_core.py",
    "bbo.py",
    "paired_bbo.py",
]


def run(what):
    print(">>>", what, flush=True)
    env = dict(
        os.environ,
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        TZ="UTC",
        PYTHONHASHSEED="0",
        PYTHONOPTIMIZE="0",
    )
    subprocess.run([sys.executable, *what.split()], cwd=HERE, env=env, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", choices=[1, 2, 3], type=int, default=1)
    args = parser.parse_args()
    run("choose.py")
    run("-m unittest -v test_pool")
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        tape = pool.submit(run, "same_side.py --all")
        others = [pool.submit(run, s) for s in INDEPENDENT]
        tape.result()
        more = [pool.submit(run, s) for s in ("paired.py", "ticket_check.py")]
        for job in others + more:
            job.result()
        more = [
            pool.submit(run, s)
            for s in (
                "rolling.py",
                "combined.py",
                "paired_tail.py",
                "costs.py",
                "paired_check.py",
            )
        ]
        for job in more:
            job.result()
    run("roll_tail.py")
    run("daily_audit.py")
    run("dashboard.py")
    run("verify.py --numbers-only")


if __name__ == "__main__":
    main()
