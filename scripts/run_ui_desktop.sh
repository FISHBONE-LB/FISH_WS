#!/usr/bin/env bash
# Desktop entry: use the normal deployment environment and single-instance lock.
set -euo pipefail

desktop_script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
desktop_project_root="$(cd -- "${desktop_script_dir}/.." && pwd)"
desktop_log_dir="${desktop_project_root}/reports/ui"
mkdir -p "${desktop_log_dir}"
desktop_log="${desktop_log_dir}/desktop-launch.log"

cd "${desktop_project_root}"
export QT_QPA_PLATFORM=xcb
printf '\n[%s] 桌面启动邦邦巡检平台\n' "$(date --iso-8601=seconds)" >>"${desktop_log}"
desktop_exit_code=0
bash "${desktop_script_dir}/run_ui.sh" "$@" >>"${desktop_log}" 2>&1 || desktop_exit_code=$?
if (( desktop_exit_code != 0 )); then
  if command -v notify-send >/dev/null 2>&1; then
    notify-send --app-name="邦邦巡检平台" "界面启动未完成" \
      "界面可能已在运行。详细日志：${desktop_log}" || true
  fi
fi
exit "${desktop_exit_code}"
