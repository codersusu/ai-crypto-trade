#!/usr/bin/env bash
# Offline only. Full replay writes results in this checkout, so use a fresh copy.
set -euo pipefail
cd "$(dirname "$0")"
unset PYTHONOPTIMIZE
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
step() { python3 "engine/twelve/${1}12.py" "${@:2}"; }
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
    sha256sum --quiet -c results/round12/files.sha256
    step verify
    exit ;;
  ""|--sample|--accounts) ;;
  *) echo 'Usage: bash reproduce12.sh [--verify|--sample|--accounts]' >&2; exit 2 ;;
esac
place research/data11/inputs/calendar.npz ai-trade-lab-r11b-calendar.npz
place research/data11/inputs/hours.npz ai-trade-lab-r11-hours.npz
step fixtures
step plan
if [[ "${1:-}" == --sample ]]; then
  step verify --sample
  exit
fi
step rebuild
step run --accounts
step forensics
if [[ "${1:-}" == --accounts ]]; then
  echo "Main ledgers rebuilt. Other results are unchanged."
  exit
fi
step run --all-starts
step run --other-starts
step clock
step audit
step stats
step paired
step report
step verify
sha256sum --quiet -c results/round12/files.sha256
