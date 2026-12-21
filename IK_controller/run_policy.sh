#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="$ROOT/IK_controller/.venv-policy/bin/python"
if [[ ! -x "$PYTHON" ]]; then
  echo "缺少独立策略环境: $PYTHON" >&2
  exit 1
fi
export LD_PRELOAD="${LD_PRELOAD:-/usr/lib/x86_64-linux-gnu/libstdc++.so.6:/usr/lib/x86_64-linux-gnu/libgcc_s.so.1}"
export OMP_NUM_THREADS="${POLICY_CPU_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${POLICY_CPU_THREADS:-1}"
export MKL_NUM_THREADS="${POLICY_CPU_THREADS:-1}"
export NUMEXPR_NUM_THREADS="${POLICY_CPU_THREADS:-1}"
export PYTHONUNBUFFERED=1
cd "$ROOT"
exec "$PYTHON" "$@"
