#!/usr/bin/env bash
# Compatibility alias for the scene UI's former independent entry.
set -euo pipefail
scene_script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec bash "${scene_script_dir}/run_ui.sh" "$@"
