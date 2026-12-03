#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

MODE="full"
RESUME=1
WORKERS=2
while (($#)); do
  case "$1" in
    --smoke) MODE="smoke" ;;
    --resume) RESUME=1 ;;
    --no-resume) RESUME=0 ;;
    --workers)
      shift
      [[ $# -gt 0 ]] || { echo "--workers needs a positive integer" >&2; exit 2; }
      WORKERS="$1"
      [[ "$WORKERS" =~ ^[1-4]$ ]] || { echo "--workers must be between 1 and 4 on the configured 16 GB server" >&2; exit 2; }
      ;;
    -h|--help)
      cat <<'HELP'
Usage: scripts/rebuttal/run_ebro_all.sh [--smoke] [--resume|--no-resume] [--workers N]

  --smoke       Run a reduced isolated check (never writes into full experiment outputs).
  --resume      Reuse validated completed jobs and stages (default).
  --no-resume   Re-run orchestration stages; valid individual jobs are still reused.
  --workers N   Concurrent model jobs, default 2, maximum 4.
HELP
      exit 0
      ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
  shift
done

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export NUMBA_NUM_THREADS=1
export MPLBACKEND=Agg
export R1_WORKERS="$WORKERS"

PYTHON="${EBRO_PYTHON:-$ROOT/.venv/bin/python}"
if [[ ! -x "$PYTHON" ]]; then
  BOOTSTRAP_PYTHON="${PYTHON_BOOTSTRAP:-}"
  if [[ -z "$BOOTSTRAP_PYTHON" ]]; then
    BOOTSTRAP_PYTHON="$(command -v python3.10 || command -v python3.11 || command -v python3 || true)"
  fi
  if [[ -z "$BOOTSTRAP_PYTHON" ]]; then
    echo "Python 3.10 or 3.11 is required to create .venv; install one or set PYTHON_BOOTSTRAP." >&2
    exit 2
  fi
  "$BOOTSTRAP_PYTHON" -c 'import sys; assert sys.version_info[:2] in ((3, 10), (3, 11)), sys.version'
  "$BOOTSTRAP_PYTHON" -m venv "$ROOT/.venv"
  PYTHON="$ROOT/.venv/bin/python"
fi
"$PYTHON" -c 'import sys; assert sys.version_info[:2] in ((3, 10), (3, 11)), f"Expected Python 3.10 or 3.11, got {sys.version}"'
if ! "$PYTHON" -c 'import numpy, pandas, pyarrow, yaml, sklearn, scipy, torch, matplotlib' >/dev/null 2>&1; then
  "$PYTHON" -m pip install --upgrade pip
  "$PYTHON" -m pip install -r "$ROOT/requirements-ebro-cpu.txt"
fi
export EBRO_PYTHON="$PYTHON"

if [[ "$MODE" == "smoke" ]]; then
  exec "$PYTHON" "$ROOT/scripts/rebuttal/ebro_pipeline.py" smoke --workers 1 --out reports/rebuttal/ebro_smoke
fi

OUT="$ROOT/reports/rebuttal/ebro"
STATE="$OUT/state"
STATE_DIR="$STATE/full"
mkdir -p "$STATE_DIR" "$OUT/logs"
if [[ -f "$STATE_DIR/run_id" ]]; then
  RUN_ID="$(<"$STATE_DIR/run_id")"
else
  RUN_ID="$(date +%Y%m%d-%H%M%S)"
  printf '%s\n' "$RUN_ID" > "$STATE_DIR/run_id"
fi
LOG_DIR="$OUT/logs/$RUN_ID"
mkdir -p "$LOG_DIR" "$LOG_DIR/jobs"
export EBRO_JOB_LOG_DIR="$LOG_DIR/jobs"
TIMINGS="$LOG_DIR/stages.tsv"
if [[ ! -f "$TIMINGS" ]]; then
  printf 'stage\tstart\tend\tstatus\n' > "$TIMINGS"
fi

PYTHON_RUNNER=("$PYTHON" "$ROOT/scripts/rebuttal/ebro_train_many.py")
PIPELINE=("$PYTHON" "$ROOT/scripts/rebuttal/ebro_pipeline.py")

run_stage() {
  local name="$1" verify_stage="$2"
  shift 2
  local marker="$STATE_DIR/$name.done"
  local log="$LOG_DIR/$name.log"
  local start end status rc
  if ((RESUME)) && [[ -f "$marker" ]] && "${PIPELINE[@]}" verify --stage "$verify_stage" --out "$OUT" >/dev/null 2>&1; then
    printf '[skip] %s: verified completion marker\n' "$name"
    return 0
  fi
  start="$(date --iso-8601=seconds)"
  printf '%s\t%s\t\tRUNNING\n' "$name" "$start" >> "$TIMINGS"
  printf '\n[%s] START %s\n' "$start" "$name" | tee -a "$log"
  set +e
  "$@" 2>&1 | tee -a "$log"
  rc=${PIPESTATUS[0]}
  set -e
  if ((rc == 0)); then
    set +e
    "${PIPELINE[@]}" verify --stage "$verify_stage" --out "$OUT" 2>&1 | tee -a "$log"
    rc=${PIPESTATUS[0]}
    set -e
  fi
  end="$(date --iso-8601=seconds)"
  if ((rc == 0)); then
    printf '%s\n' "$end" > "$marker"
    status="OK"
  else
    status="FAILED($rc)"
  fi
  printf '%s\t%s\t%s\t%s\n' "$name" "$start" "$end" "$status" >> "$TIMINGS"
  printf '[%s] END %s status=%s\n' "$end" "$name" "$status" | tee -a "$log"
  return "$rc"
}

run_many() {
  local jobs="$1"
  "${PYTHON_RUNNER[@]}" --jobs "$jobs" --workers "$WORKERS"
}

tune_redlgcp() {
  local stage="$1"
  "$PYTHON" scripts/rebuttal/ebro_tune.py make "$stage"
  run_many "$OUT/tuning/jobs_$stage.txt"
  "$PYTHON" scripts/rebuttal/ebro_tune.py select "$stage"
}

run_stage preflight data "${PIPELINE[@]}" validate --out reports/rebuttal/ebro
run_stage redlgcp_tune_lr redlgcp_selection_lr tune_redlgcp lr
run_stage redlgcp_tune_spatial redlgcp_selection_spatial_ls tune_redlgcp spatial_ls
run_stage redlgcp_tune_temporal redlgcp_selection_temporal_ls tune_redlgcp temporal_ls
run_stage redlgcp_tune_tau redlgcp_tau "$PYTHON" scripts/rebuttal/ebro_tune.py tau
run_stage baseline_tuning baseline_tuning "$PYTHON" scripts/rebuttal/ebro_baseline_tune.py
run_stage neural_tuning neural_tuning "$PYTHON" scripts/rebuttal/ebro_neural_tune.py --stage grid --workers "$WORKERS"
run_stage final_configs final_configs "$PYTHON" scripts/rebuttal/ebro_finalize_configs.py --out reports/rebuttal/ebro --seeds 1-10
run_stage redlgcp_final redlgcp_final run_many "$OUT/jobs_test.txt"
run_stage neural_final neural_final "$PYTHON" scripts/rebuttal/ebro_neural_tune.py --stage final --workers "$WORKERS"
run_stage classical_baselines classical_baselines "$PYTHON" scripts/rebuttal/ebro_baselines.py
run_stage redlgcp_scoring redlgcp_scoring "$PYTHON" scripts/rebuttal/ebro_score.py --workers "$((WORKERS < 2 ? WORKERS : 2))"
run_stage final_evaluation final_evaluation "$PYTHON" scripts/rebuttal/ebro_evaluate.py

printf '\nEbro pipeline completed. Results: %s/results\nLogs: %s\n' "$OUT" "$LOG_DIR"
