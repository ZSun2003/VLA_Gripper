#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
umask 077
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2 USE_TF=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python_bin="${VOICE_PYTHON:-}"
if [[ -z "$python_bin" ]]; then
  if [[ -x "$HOME/.envs/python/bin/python" ]]; then
    python_bin="$HOME/.envs/python/bin/python"
  else
    python_bin=python3
  fi
fi
case "${1:-}" in
  calibrate) shift; exec "$python_bin" -B -u -m VOICE.audio_io "$@" ;;
  review) shift; exec "$python_bin" -B -u -m VOICE.review "$@" ;;
  record) shift; exec "$python_bin" -B -u -m VOICE.desktop --record-only "$@" ;;
  demo)
    shift
    if [[ $# -eq 0 ]] && command -v systemd-run >/dev/null && systemctl --user show-environment >/dev/null 2>&1; then
      exec "$python_bin" -B -u -m VOICE.demo_window
    fi
    exec "$python_bin" -B -u -m VOICE.demo --fps 6 "$@" ;;
  test) shift; exec "$python_bin" -B -u -m VOICE.test_flow "$@" ;;
  *) exec "$python_bin" -B -u -m VOICE.desktop "$@" ;;
esac
