#!/usr/bin/env bash
# Robustness check: run steps 01-05 for seeds 123 and 2026 (seed 42 is the main run, not repeated here).
# Outputs go to results/seed_<n>/ and data/processed/seed_<n>/ (see config.py).
set -euo pipefail
cd "$(dirname "$0")/.."

PY=python
[ -x .venv/Scripts/python ] && PY=.venv/Scripts/python
[ -x .venv/bin/python ] && PY=.venv/bin/python

for seed in 123 2026; do
  echo "=== seed $seed ==="
  export CHURN_SEED=$seed
  start=$SECONDS

  for s in 01_prepare_data 02_tune_and_train 03_predict 04_rq1_metrics 05_rq2_operating_points; do
    echo ">>> scripts/$s.py (seed $seed)"
    "$PY" "scripts/$s.py"
  done

  echo "=== seed $seed done in $((SECONDS - start)) s ==="
done
