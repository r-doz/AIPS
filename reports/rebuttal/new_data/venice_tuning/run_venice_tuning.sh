#!/bin/bash
# Venice-Chioggia: tune Red-LGCP on the validation weeks, then re-run the 80 test runs with the selected
# setting (scripts/rebuttal/venice_tune.py). Finished runs are skipped, so it can be restarted.
# Usage (from anywhere): bash reports/rebuttal/new_data/venice_tuning/run_venice_tuning.sh [parallel runs, default 5]
set -e
cd "$(dirname "$0")/../../../.."   # repository root (training reads data paths relative to it)
N=${1:-5}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
T=reports/rebuttal/new_data/venice_tuning
train() {
  [ -s "$1" ] || return 0
  xargs -P "$N" -I{} bash -c 'nice -n 15 python scripts/rebuttal/ik_train.py --config "{}" > "{}.log" 2>&1; echo "trained {} exit=$? $(date +%H:%M)"' < "$1" || true
}
tune() { (cd scripts/rebuttal && nice -n 10 python venice_tune.py "$@"); }
echo "START $(date)"
for s in A B C; do
  tune make $s; train $T/jobs_$s.txt; tune select $s
done
tune tau
tune make test; train $T/jobs_test.txt
tune evaluate
echo "VENICE TUNING DONE $(date)"
