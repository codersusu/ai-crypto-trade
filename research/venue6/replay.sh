#!/usr/bin/env bash
# Usage: bash research/venue6/replay.sh [absolute path to repository root]
# Offline snapshot needed in inputs/frozen plus the repository's main inputs.
set -euo pipefail
root="$(realpath "${1:-$(dirname "$0")/../..}")"
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1
sha256sum --check PLAN.sha256
sha256sum --check aliases_plan.sha256
sha256sum --check gate_plan.sha256
sha256sum --check gate_inputs.sha256 --quiet
sha256sum --check inputs.sha256 --quiet
python3 replay.py "$root"
python3 aliases.py "$root"
python3 extra_checks.py "$root"
python3 pair_tail.py "$root"
python3 gate_check.py "$root"
python3 verify.py
