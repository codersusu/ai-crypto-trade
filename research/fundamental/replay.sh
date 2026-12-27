#!/usr/bin/env bash
# Run offline from research/fundamental/ or pass the absolute path to the study repo.
set -euo pipefail
root="$(realpath "${1:-$(dirname "$0")/../..}")"
cd "$(dirname "$0")"
sha256sum --check plan.sha256
sha256sum --check features.sha256
export PYTHONDONTWRITEBYTECODE=1
python3 study.py "$root"
python3 diagnose.py "$root"
python3 attribution.py "$root"
python3 placebo.py "$root"
