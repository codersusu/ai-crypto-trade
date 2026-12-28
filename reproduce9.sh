#!/usr/bin/env bash
# Full deterministic offline replay. Run in a writable copy of the round 9 package.
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
for root in . research/venue6 research/data7 research/data8 research/data9
do
  (cd "$root" && sha256sum --quiet -c inputs.sha256)
done
sha256sum --quiet -c research/data8/evidence.sha256
sha256sum --quiet -c research/data9/evidence.sha256
python3 engine/seven/check_engine.py
python3 engine/nine/test9.py
python3 research/data7/assemble.py
python3 research/data7/controls.py inspect
python3 research/data7/survey.py report
python3 research/data7/interruptions.py
python3 research/data7/bounds.py compare
python3 research/data7/sessions.py audit
python3 research/data7/tail_fees.py
python3 research/data7/extremes.py
for step in lock accounts restarts audit monthly reference events placebo origins settlements squeeze unwind quality closeout omit comparison screen breakdown
do
  printf '%s  %s\n' "$(date -u +%T)" "$step"
  python3 "engine/nine/${step}9.py"
done
if [[ "${1:-}" != "--tables-only" ]]; then
  python3 engine/nine/report9.py
  python3 engine/nine/verify9.py
fi
