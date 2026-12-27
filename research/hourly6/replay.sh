#!/usr/bin/env bash
# Uses checked-in main codes, local data and an optional offline hourly snapshot.
set -euo pipefail
where="$(dirname "$0")"
base="$(realpath "${1:-$where/../..}")"
unit="$(realpath "${2:-$base/research/audit6}")"
cd "$where"
sha256sum -c plan.sha256
sha256sum -c followup.sha256
if [[ -f inputs.sha256 ]]; then sha256sum -c inputs.sha256; fi
python3 replay.py --root "$base" --audit-dir "$unit"
python3 check.py "$base"
python3 statistics6.py
