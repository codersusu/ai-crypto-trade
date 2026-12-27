#!/usr/bin/env bash
# Offline replication against a complete ai-trade-lab checkout with frozen inputs.
set -euo pipefail
root="$(realpath "${1:-$(dirname "$0")/../..}")"
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1
python3 risk.py "$root"
python3 mapping.py "$root"
python3 pairs.py "$root"
python3 lot.py "$root"
python3 verify.py "$root"
