#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-python}"
GPU="${GPU:-0}"
CKPT_DIR="${CKPT_DIR:-${REPO_ROOT}/checkpoints}"
CONFIGS_DIR="${CONFIGS_DIR:-${REPO_ROOT}/configs_local/task3}"
OUT_ROOT="${OUT_ROOT:-${REPO_ROOT}/runs/evaluation}"
TABLES_DIR="${TABLES_DIR:-${REPO_ROOT}/runs/tables}"

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  echo "Usage: $0 [method_name] [case_name]"
  echo "If arguments are omitted, evaluates all 142 camera-ready cases sequentially and aggregates tables."
  echo "Environment: PYTHON=python GPU=0 CKPT_DIR=<dir> CONFIGS_DIR=<dir> OUT_ROOT=<dir> TABLES_DIR=<dir>"
  exit 0
fi

export HDF5_USE_FILE_LOCKING=FALSE

if [[ $# -ge 2 ]]; then
  METHOD="$1"
  CASE="$2"
  CKPT="${CKPT_DIR}/stage3/${METHOD}_ep80.pth"
  CUDA_VISIBLE_DEVICES="${GPU}" "${PYTHON}" "${REPO_ROOT}/evaluation/run_case.py" \
    --method "${METHOD}" \
    --case "${CASE}" \
    --checkpoint "${CKPT}" \
    --configs-dir "${CONFIGS_DIR}" \
    --output-root "${OUT_ROOT}" \
    --cleanup-png-after-merge
  exit 0
fi

while read -r METHOD CASE; do
  CKPT="${CKPT_DIR}/stage3/${METHOD}_ep80.pth"
  if [[ ! -f "${CKPT}" ]]; then
    echo "Skipping ${METHOD} (${CASE}): checkpoint not found at ${CKPT}" >&2
    continue
  fi
  CUDA_VISIBLE_DEVICES="${GPU}" "${PYTHON}" "${REPO_ROOT}/evaluation/run_case.py" \
    --method "${METHOD}" \
    --case "${CASE}" \
    --checkpoint "${CKPT}" \
    --configs-dir "${CONFIGS_DIR}" \
    --output-root "${OUT_ROOT}" \
    --cleanup-png-after-merge
done < <("${PYTHON}" "${REPO_ROOT}/evaluation/run_case.py" --list)

"${PYTHON}" "${REPO_ROOT}/evaluation/aggregate_tables.py" \
  --eval-root "${OUT_ROOT}" \
  --output-dir "${TABLES_DIR}" \
  --skip-sensitivity
