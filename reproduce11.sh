#!/usr/bin/env bash
# Run in a writable copy. No download, exchange credential, trading connection or live action.
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
step() {
  printf '%s  %s\n' "$(date -u +%T)" "$*"
  python3 "engine/eleven/${1}11.py" "${@:2}"
}
case "${1:-}" in
  --verify)
    step boundary
    step verify --hash
    exit ;;
  ""|--main|--appendix) ;;
  *) echo 'Usage: bash reproduce11.sh [--verify|--main|--appendix]' >&2; exit 2 ;;
esac
# Offline delivery keeps the larger hourly input separate. Accept it next to
# the extracted directory or inside that directory, without overwriting an input.
dest=research/data11/inputs/hours.npz
if [[ ! -e "$dest" ]]; then
  for source in ai-trade-lab-r11-hours.npz ../ai-trade-lab-r11-hours.npz; do
    if [[ -f "$source" ]]; then
      mkdir -p research/data11/inputs
      ln "$source" "$dest" 2>/dev/null || cp --no-clobber "$source" "$dest"
      break
    fi
  done
fi
(cd research/data11 && sha256sum --quiet -c inputs.sha256)
if [[ "${1:-}" != "--appendix" ]]; then
  step boundary
  step books
  step check_inputs
  step intraday --check
  step study
  step early_audit
  step accounts
  step accounts --restarts
  step decision
  step oracle
  step allpaths
  step robust
  step friction
  step strength
  step episodes
  step capture
  step verify --basic
fi
if [[ "${1:-}" != "--main" ]]; then
  step diagnostics
  step timing
  step trace
  step coreplan
  step coreclock
  step holdplan
  step hold
  step report
  step verify --hash
fi
