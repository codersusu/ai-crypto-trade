"""Reproduce the fixed study in a separate, clean checkout. List only by default.

Use --run to execute. The downloads, panels and observations stages can use
public HTTP(S) sources. Models and replays use local files only. Do not refresh
the publisher's rolling article, macro and directory snapshots for replication.
"""

import argparse
from hashlib import sha256
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
STAGES = {
    "tests": [
        "-m unittest -q test_intraday",
    ],
    "downloads": [
        "archive.py m1 mark fund m5 premium d1 --jobs 5 --check",
        "archive.py oi --jobs 4",
        "oi_integrity.py",
        "positioning.py --warmup",
        "external.py events",
        "news.py --data",
        "notices.py fetch",
        "supplement.py extra direct",
        "catalog.py --daily",
        "daily_check.py collect",
        "early_hl.py --collect",
    ],
    "panels": [
        "panel.py m1",
        "repair.py m1",
        "panel.py mark",
        "repair.py mark",
        "markgaps.py",
        "panel.py fund",
        "settlements.py",
        "panel.py m5",
        "repair.py m5",
        "panel.py premium",
        "repair.py premium",
        "premiumgaps.py",
        "positioning.py",
        "membership.py",
        "daily_check.py hours compare",
        "retrace.py",
        "rank_check.py compare",
        "quality.py coverage manifests",
        "notices.py scan",
    ],
    "observations": [
        "liquidations.py",
        "annstudy.py",
        "headline_capacity.py",
        "macro.py",
        "tapes.py",
        "disputes.py",
        "triangulate.py",
        "book.py",
        "bbo_check.py --capture",
        "more_quotes.py",
    ],
    "signals": [
        "signals.py main attribution oi",
        "quality.py positioning",
        "early_hl.py",
    ],
    "accounts": [
        "evaluate.py",
        "eventstudy.py",
    ],
    "tables": [
        "evaluate.py --collate",
        "eventstudy.py --collate",
        "lineage.py",
        "notices.py impact residuals",
        "economics.py",
        "inference.py",
    ],
    "sensitivity": [
        "mechanisms.py main oi calibration",
        "rank_check.py blackout",
        "source_robustness.py main oi",
        "source_robustness.py main oi --expanded",
        "price_checks.py",
        "price_checks.py --collate",
        "tailrisk.py",
        "tailrisk.py --collate",
        "clock_audit.py",
        "clock_audit.py --collate",
        "bbo_check.py",
        "passive.py main oi",
        "arrival.py main oi",
        "prefix.py main minute attribution oi ledger",
    ],
    "publish": [
        "report.py",
        "verify.py",
    ],
}


def compare_inputs():
    # A revision of a remote source must not silently overwrite the benchmark.
    old = {}
    for line in (HERE / "SHA256SUMS").read_text().splitlines():
        dgst, name = line.split("  ", 1)
        if name.startswith(("sources/", "../")):
            old[name] = dgst
    changed = [
        f
        for f, d in old.items()
        if not (HERE / f).is_file() or sha256((HERE / f).read_bytes()).hexdigest() != d
    ]
    if changed:
        raise RuntimeError(
            f"Data snapshot changed: {changed}. Compare logs with the original commit."
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--run",
        action="store_true",
        help="execute selected stages in order, updating local tables",
    )
    p.add_argument("--from-stage", choices=STAGES, default="tests")
    p.add_argument("--through", choices=STAGES, default="publish")
    args = p.parse_args()
    stages = list(STAGES)
    a = stages.index(args.from_stage)
    b = stages.index(args.through) + 1
    if a >= b:
        p.error("First stage cannot follow last stage")
    env = dict(
        os.environ,
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        PYTHONHASHSEED="0",
        PYTHONUNBUFFERED="1",
    )
    if args.run and (not __debug__ or env.get("PYTHONOPTIMIZE", "0") not in ("0", "")):
        p.error("Python assertions must be enabled")
    for stage in stages[a:b]:
        print(f"\n[{stage}]", flush=True)
        if stage == "signals" and args.run:
            compare_inputs()
        for item in STAGES[stage]:
            print("python3 " + item, flush=True)
            if args.run:
                start = time.monotonic()
                subprocess.run(
                    [sys.executable, *item.split()], check=True, env=env, cwd=HERE
                )
                print(f"{item}  {time.monotonic() - start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
