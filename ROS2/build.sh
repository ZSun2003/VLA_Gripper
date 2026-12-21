#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OFFICIAL_SRC="${REBOT_ROS2_SRC:-$ROOT/vendor/Seeed_reBot_Arm_B601-RS_Databank/official/rebotarm_ros2/src}"

if [[ -z "${ROS_DISTRO:-}" ]]; then
  echo "请先 source /opt/ros/<humble或jazzy>/setup.bash" >&2
  exit 1
fi
if ! command -v colcon >/dev/null 2>&1; then
  echo "缺少 colcon，请安装 python3-colcon-common-extensions" >&2
  exit 1
fi
if [[ ! -d "$OFFICIAL_SRC/rebotarm_msgs" ]]; then
  echo "找不到官方 ROS2 工作区: $OFFICIAL_SRC" >&2
  exit 1
fi

cd "$ROOT"
colcon build \
  --base-paths "$ROOT/src" "$OFFICIAL_SRC" \
  --packages-up-to vla_gripper_control
