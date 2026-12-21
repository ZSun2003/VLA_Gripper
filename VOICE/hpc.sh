#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_TF=0 OMNI_KIT_ACCEPT_EULA=YES
export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
unset PYTHONPATH PYTHONHOME LD_LIBRARY_PATH VIRTUAL_ENV CONDA_PREFIX
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 BATCH_CPU_THREADS=2
export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6:/usr/lib/x86_64-linux-gnu/libgcc_s.so.1
if test -f Gripper_models/Environment_models/nvidia_egl_vulkan_icd.json; then
  export VK_ICD_FILENAMES="$PWD/Gripper_models/Environment_models/nvidia_egl_vulkan_icd.json" VK_DRIVER_FILES="$PWD/Gripper_models/Environment_models/nvidia_egl_vulkan_icd.json"
fi
exec .venv/bin/python -B -u -m VOICE.server "$@"
