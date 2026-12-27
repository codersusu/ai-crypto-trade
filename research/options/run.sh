#!/bin/sh
# Offline only. To acquire the historical public inputs in an empty checkout,
# first run python3 collect.py && python3 spotcheck.py in this directory.
# A later archive may differ. The exact snapshot used Python 3.12.14,
# NumPy 2.3.5 and pandas 2.2.3.
set -eu
cd "$(dirname "$0")"
if [ ! -f hourly_check.csv ]; then
  echo 'Missing snapshot. From the script directory, first run python3 collect.py && python3 spotcheck.py' >&2
  exit 2
fi
if [ -f INPUTS.sha256 ]; then sha256sum -c INPUTS.sha256; fi
python3 replay.py
python3 audit.py
