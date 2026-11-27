#!/usr/bin/env bash
# Full pipeline: scripts compute (raw -> processed -> predictions -> tables -> figures),
# pytest verifies pipeline integrity, and notebooks provide read-only narrative walkthroughs.
set -euo pipefail
cd "$(dirname "$0")"

# Plain byte order so the globs sort 05_ < 05b < 05c < 06_ < 06b on every machine
export LC_ALL=C

PY=python
[ -x .venv/Scripts/python ] && PY=.venv/Scripts/python
[ -x .venv/bin/python ] && PY=.venv/bin/python

# 1. scripts/01 ... 05, 05b, 05c, 06, 06b (in this order)
for s in scripts/0*.py; do
  echo ">>> $s"
  "$PY" "$s"
done

# 2. tests
echo ">>> pytest"
"$PY" -m pytest tests

# 3. notebooks (00_eda and 01_results_walkthrough)
for nb in notebooks/0*.ipynb; do
  echo ">>> $nb"
  "$PY" -m jupyter nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.kernel_name=telco-churn "$nb"
done
