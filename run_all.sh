#!/usr/bin/env bash
# Full pipeline: tests, then scripts compute (raw -> processed -> predictions -> tables/figures);
# notebooks only read results/ and narrate, so they are executed after the scripts.
set -euo pipefail
cd "$(dirname "$0")"

# Plain byte order so the globs sort 05_ < 05b < 06 on every machine
export LC_ALL=C

PY=python
[ -x .venv/Scripts/python ] && PY=.venv/Scripts/python
[ -x .venv/bin/python ] && PY=.venv/bin/python

echo ">>> pytest"
"$PY" -m pytest tests

# scripts/01 ... 05, 05b, 06 (in this order)
for s in scripts/0*.py; do
  echo ">>> $s"
  "$PY" "$s"
done

# notebooks 00 ... 05, 05b (06 is added when it exists)
for nb in notebooks/0*.ipynb; do
  echo ">>> $nb"
  "$PY" -m jupyter nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.kernel_name=telco-churn "$nb"
done
