#!/usr/bin/env bash
# Full offline replay, with the supplied local data snapshots. Never overwrites round 5 parameters.
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1
sha256sum --quiet -c inputs.sha256
sha256sum --quiet -c locked.sha256
python3 engine/freeze6.py
sha256sum -c round6.sha256
python3 engine/study6.py
python3 engine/placebo6.py
python3 engine/units6.py
python3 engine/dates6.py
python3 engine/chart6.py
bash research/audit6/replay.sh
bash research/hourly6/replay.sh
bash research/venue6/replay.sh
python3 engine/decision6.py
