#!/bin/bash
# Runs steps 03 -> 07 one after another; stops at the first failure.
cd "$(dirname "$0")/.."
PY=${PY:-env/venv/bin/python}
for s in 03_methods 04_sensitivity 05_allocate 06_full_eval 07_select; do
  echo "=== $s start $(date +%H:%M)"
  $PY -u scripts/$s.py > logs/$s.log 2>&1 || { echo "=== $s FAILED $(date +%H:%M)"; echo "| $(date +%H:%M) | $s | FAILED, see logs/$s.log |" >> logs/PROGRESS.md; exit 1; }
  echo "=== $s done $(date +%H:%M)"
done
echo "| $(date +%H:%M) | ALL | Steps 03-07 finished |" >> logs/PROGRESS.md
