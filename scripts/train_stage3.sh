#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-python}"
GPU="${GPU:-0}"
JOB="${1:-lace_seed0}"
CONFIGS_DIR="${CONFIGS_DIR:-${REPO_ROOT}/configs_local/task3/train}"
RUNS_ROOT="${RUNS_ROOT:-${REPO_ROOT}/runs}"

if [[ "${JOB}" == "-h" || "${JOB}" == "--help" ]]; then
  echo "Usage: $0 [job_name]"
  echo "Example: GPU=0 $0 lace_seed0"
  echo "Environment: PYTHON=python GPU=0 CONFIGS_DIR=<dir> RUNS_ROOT=<dir>"
  exit 0
fi

export HDF5_USE_FILE_LOCKING=FALSE
cd "${REPO_ROOT}/task3"
CUDA_VISIBLE_DEVICES="${GPU}" PYTHONUNBUFFERED=1 \
  "${PYTHON}" train.py --safe \
  --config "${CONFIGS_DIR}/${JOB}.json" \
  --run-dir "${RUNS_ROOT}/formal/${JOB}" \
  --full-run
