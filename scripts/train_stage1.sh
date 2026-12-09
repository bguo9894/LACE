#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-python}"
GPU="${GPU:-0}"
CONFIG="${1:-${REPO_ROOT}/configs_local/task1/e2vid.json}"

if [[ "${CONFIG}" == "-h" || "${CONFIG}" == "--help" ]]; then
  echo "Usage: $0 [path/to/task1_config.json]"
  echo "Environment: PYTHON=python GPU=0"
  exit 0
fi

export HDF5_USE_FILE_LOCKING=FALSE
cd "${REPO_ROOT}/task1"
CUDA_VISIBLE_DEVICES="${GPU}" PYTHONUNBUFFERED=1 \
  "${PYTHON}" train.py --config "${CONFIG}" --limited_memory
