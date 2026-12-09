#!/usr/bin/env bash
# Independent workbench entry, using the same live device lock as run_ui.sh.
set -euo pipefail
workbench_script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
workbench_project_root="$(cd -- "${workbench_script_dir}/.." && pwd)"
for workbench_arg in "$@"; do
  if [[ "${workbench_arg}" == "--preview" || "${workbench_arg}" == "--help" || "${workbench_arg}" == "-h" ]]; then
    exec /usr/bin/python3 "${workbench_project_root}/go2_jiaohu/workbench_ui.py" "$@"
  fi
done
if command -v flock >/dev/null 2>&1; then
  workbench_lock="${XDG_RUNTIME_DIR:-/tmp}/bangbang-ui-${UID:-1000}.lock"
  exec 9>"${workbench_lock}"
  if ! flock -n 9; then
    echo "已有 UI 占用设备；请先退出，或使用 --preview 查看工作台。" >&2
    exit 1
  fi
fi
source "${workbench_script_dir}/env.sh"
bash "${workbench_project_root}/scripts/prepare_audio.sh"
export ALSA_CONFIG_PATH="${workbench_project_root}/go2_jiaohu/config/alsa-pulse.conf"
if [[ ! -f "${workbench_project_root}/ros2_ws/install/setup.bash" ]]; then
  echo "ROS 2 工作空间尚未构建，请先运行 scripts/build.sh" >&2
  exit 1
fi
cd "${workbench_project_root}/go2_jiaohu"
exec python3 workbench_ui.py "$@"
