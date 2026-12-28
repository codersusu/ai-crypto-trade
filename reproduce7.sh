#!/usr/bin/env bash
# Full round 7 offline replay. Run in a copy of the supplied offline package.
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
sha256sum --quiet -c inputs.sha256
(cd research/venue6 && sha256sum --quiet -c inputs.sha256)
(cd research/data7 && sha256sum --quiet -c inputs.sha256)
python3 engine/seven/check_engine.py
python3 research/data7/assemble.py
python3 research/data7/controls.py inspect
python3 research/data7/survey.py report
python3 research/data7/interruptions.py
python3 research/data7/bounds.py compare
python3 research/data7/sessions.py audit
python3 research/data7/tail_fees.py
python3 research/data7/extremes.py
python3 research/data7/provenance.py
python3 engine/seven/freeze.py
for task in rebuild suite ledger limits complement breadth weekly timing fee_study carry bridge robustness conflict_trace pools hourly portability precision
do
  printf '%s\n' "Round 7  $task"
  python3 "engine/seven/$task.py"
done
python3 engine/seven/explain.py
python3 engine/seven/verify.py
python3 engine/seven/audit_margin.py
python3 engine/seven/guard_check.py
python3 engine/seven/chart.py
