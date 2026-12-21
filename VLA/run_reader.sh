#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_TF=0
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 BATCH_CPU_THREADS=2
exec .venv/bin/python -B -u -m VLA.reader "$@"
