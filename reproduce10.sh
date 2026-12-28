#!/usr/bin/env bash
# Full deterministic offline replay. Run in a writable copy of the round 10 package.
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
for root in . research/venue6 research/data7 research/data8 research/data9 research/data10
do
  (cd "$root" && sha256sum --quiet -c inputs.sha256)
done
sha256sum --quiet -c research/data8/evidence.sha256
sha256sum --quiet -c research/data9/evidence.sha256
sha256sum --quiet -c research/data10/evidence.sha256
python3 engine/seven/check_engine.py
python3 engine/nine/test9.py
python3 engine/ten/test10.py
python3 research/data7/assemble.py
python3 research/data7/controls.py inspect
python3 research/data7/survey.py report
python3 research/data7/interruptions.py
python3 research/data7/bounds.py compare
python3 research/data7/sessions.py audit
python3 research/data7/tail_fees.py
python3 research/data7/extremes.py
step() {
  printf '%s  %s\n' "$(date -u +%T)" "$*"
  python3 "engine/ten/${1}10.py" "${@:2}"
}
step state
step controlpool
step reconstruct
step trials
step trials --restarts
step placebos
step coverage
step audit
step monthly
step reference
step diagnostic
step comparison
step decision
if [[ "${1:-}" != "--tables-only" ]]; then
  step quality
  step shock
  step attribution
  python3 research/data10/export10.py --check
  step report
  step verify --hash
fi
