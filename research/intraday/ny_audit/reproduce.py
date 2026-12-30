"""Run one stage in an independent checkout. The default has no network use.

Inputs cover historical public market data, no signed requests or live orders.
Receipt and results files are regenerated in place by the explicit stages.
Fresh venue archives and APIs may differ from their December 2026 versions.
"""

import argparse
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
STAGES = {
    "inputs": [
        "vision.py m1",
        "vision.py spot",
        "vision.py mark1",
        "vision.py aux",
        "vision.py oi",
        "outside.py",
        "funding.py",
        "opportunities.py",
        "disputes.py",
    ],
    "core": [
        "baselines.py",
        "features.py",
        "ridge.py",
        "independent.py",
        "performance.py",
        "legacy_signals.py",
        "fair.py",
        "causal.py",
        "release_inputs.py",
    ],
    "diagnostics": [
        "specifications.py",
        "pressure.py",
        "inference.py",
        "matched_tests.py",
        "selection.py",
        "structure.py",
        "growth.py",
        "take_profit.py",
        "neighborhood.py",
        "api_audit.py",
        "fed_days.py",
        "score_bounds.py",
        "coinbase_minutes.py",
        "coinbase_trace.py",
        "coinbase_arrival.py",
    ],
    "legacy": ["old_tape.py --workers 2", "legacy_seconds.py"],
    "binance": [
        "prints.py",
        "trade_replay.py",
        "data_impact.py",
        "joint_clock.py",
        "binance_book.py",
        "exposures.py",
    ],
    "december": [
        "venue_sources.py",
        "venue_warm.py",
        "venue_trades.py okx",
        "venue_trades.py bitget",
        "venue_windows.py bitget",
        "venue_windows.py gate",
        "gate_inputs.py",
        "december.py",
        "dec_checks.py",
        "depth.py",
        "transfer.py",
        "reconcile.py",
        "tape_proof.py",
        "oi_arrival.py",
    ],
    "bybit": ["bybit_check.py --fetch", "bywindow.py", "byfills.py"],
    "report": ["report.py"],
}
CHECKS = ["-m unittest -v test_audit", "offline.py", "cashcheck.py"]


def run(cmd):
    print(">>", cmd, flush=True)
    env = dict(
        os.environ,
        TZ="UTC",
        PYTHONHASHSEED="0",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
    )
    subprocess.run([sys.executable, *cmd.split()], env=env, cwd=HERE, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage",
        choices=["verify", "list", "tests", "all", *STAGES],
        default="verify",
        nargs="?",
    )
    key = parser.parse_args().stage
    if key == "verify":
        run("-I verify.py")
    elif key == "tests":
        for cmd in CHECKS:
            run(cmd)
    elif key == "list":
        for section, group in STAGES.items():
            print(section, "|", ", ".join(group))
    else:
        if not __debug__:
            raise RuntimeError("Enable assertions for computation")
        for section, group in STAGES.items():
            if key in (section, "all"):
                for cmd in group:
                    run(cmd)
        if key == "all":
            for cmd in CHECKS:
                run(cmd)


if __name__ == "__main__":
    main()
