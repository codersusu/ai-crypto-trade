#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1
if [ -f inputs.sha256 ]; then
    sha256sum -c inputs.sha256
fi
python3 replay.py
python3 verify.py
