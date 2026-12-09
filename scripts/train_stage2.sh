#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-python}"
GPU="${GPU:-0}"
CONFIG="${1:-${REPO_ROOT}/configs_local/task2/efnet_deblur.json}"
RUN_DIR="${2:-${REPO_ROOT}/runs/stage2/task2_efnet_deblur}"

if [[ "${CONFIG}" == "-h" || "${CONFIG}" == "--help" ]]; then
  echo "Usage: $0 [path/to/task2_config.json] [run_dir]"
  echo "Environment: PYTHON=python GPU=0"
  exit 0
fi

export HDF5_USE_FILE_LOCKING=FALSE
cd "${REPO_ROOT}/task2"
CUDA_VISIBLE_DEVICES="${GPU}" PYTHONUNBUFFERED=1 \
  "${PYTHON}" train.py --safe --config "${CONFIG}" --run-dir "${RUN_DIR}" --full-run
