#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-python}"
GPU="${GPU:-0}"
CKPT_DIR="${CKPT_DIR:-${REPO_ROOT}/checkpoints}"
CONFIGS_DIR="${CONFIGS_DIR:-${REPO_ROOT}/configs_local/task3}"
RUNS_ROOT="${RUNS_ROOT:-${REPO_ROOT}/runs}"
ANALYSIS_OUT="${ANALYSIS_OUT:-${RUNS_ROOT}/analysis}"

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  echo "Usage: $0"
  echo "Runs zero-training inference cost/FLOPs and paired reliability analyses across seeds 0,1,2."
  echo "Environment: PYTHON=python GPU=0 CKPT_DIR=<dir> CONFIGS_DIR=<dir> RUNS_ROOT=<dir> ANALYSIS_OUT=<dir>"
  exit 0
fi

export HDF5_USE_FILE_LOCKING=FALSE

CUDA_VISIBLE_DEVICES="${GPU}" "${PYTHON}" "${REPO_ROOT}/analysis/inference_cost_and_flops.py" \
  --checkpoints-dir "${CKPT_DIR}" \
  --configs-dir "${CONFIGS_DIR}/development" \
  --run-root "${RUNS_ROOT}" \
  --output-dir "${ANALYSIS_OUT}/inference_cost"

for SEED in 0 1 2; do
  CUDA_VISIBLE_DEVICES="${GPU}" "${PYTHON}" "${REPO_ROOT}/analysis/paired_reliability.py" \
    --checkpoint "${CKPT_DIR}/stage3/lace_seed${SEED}_ep80.pth" \
    --config "${CONFIGS_DIR}/holdout/lace_seed${SEED}.json" \
    --method "lace_seed${SEED}" \
    --output-dir "${ANALYSIS_OUT}/paired_reliability_seed${SEED}"
done

"${PYTHON}" "${REPO_ROOT}/analysis/paired_reliability.py" \
  --summarize-csvs \
    "${ANALYSIS_OUT}/paired_reliability_seed0/paired_reliability_frames.csv" \
    "${ANALYSIS_OUT}/paired_reliability_seed1/paired_reliability_frames.csv" \
    "${ANALYSIS_OUT}/paired_reliability_seed2/paired_reliability_frames.csv" \
  --output-dir "${ANALYSIS_OUT}/paired_reliability_3seed"
