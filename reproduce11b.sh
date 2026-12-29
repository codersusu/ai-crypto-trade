#!/usr/bin/env bash
# Offline only. Run inside a fresh writable checkout. Assertions are required.
set -euo pipefail
cd "$(dirname "$0")"
unset PYTHONOPTIMIZE
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
step() { python3 "engine/elevenb/${1}11b.py" "${@:2}"; }
place() {
  local target=$1 filename=$2 source
  [[ ! -e "$target" ]] || return 0
  for source in "$filename" "../$filename"; do
    if [[ -f "$source" ]]; then
      mkdir -p "$(dirname "$target")"
      ln "$source" "$target" 2>/dev/null || cp --no-clobber "$source" "$target"
      return 0
    fi
  done
  echo "Missing $target ($filename)" >&2
  exit 1
}
case "${1:-}" in
  --verify)
    sha256sum --quiet -c results/round11b/files.sha256
    step verify
    step report --verify
    for part in spot hedge news; do step "$part" --verify; done
    exit ;;
  ""|--main|--spot) ;;
  *) echo 'Usage: bash reproduce11b.sh [--verify|--main|--spot]' >&2; exit 2 ;;
esac
place research/data11/inputs/calendar.npz ai-trade-lab-r11b-calendar.npz
if [[ "${1:-}" != --spot ]]; then
  place research/data11/inputs/hours.npz ai-trade-lab-r11-hours.npz
  step plan
  step run
  step stats
  step check
  step report
  step news
  step verify
fi
if [[ "${1:-}" != --main ]]; then
  place research/data7/inputs/hours_spot.csv.gz ai-trade-lab-r11b-spot-hours.csv.gz
  step spot
  step hedge
fi
