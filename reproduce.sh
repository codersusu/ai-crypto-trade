#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
sha256sum -c inputs.sha256 --quiet
python3 engine/screen.py
python3 engine/manager.py
sha256sum -c locked.sha256
python3 engine/evaluate.py
python3 engine/audit.py
python3 engine/robustness.py
bash research/fundamental/replay.sh
bash research/micro/reproduce.sh
sh research/options/run.sh
python3 engine/verify.py
