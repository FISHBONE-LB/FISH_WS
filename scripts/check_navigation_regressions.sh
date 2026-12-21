#!/usr/bin/env bash
# Repeatable offline regression: no physical interface, no real navigation goal.
set -eo pipefail
audit_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${audit_root}"
source /opt/ros/humble/setup.bash
source "${audit_root}/ros2_ws/install/setup.bash"
if [[ -n "${GO2_NAV_INSTALL_BASE:-}" ]]; then
  source "${GO2_NAV_INSTALL_BASE}/setup.bash"
fi
export PYTHONNOUSERSITE=1 ROS_LOCALHOST_ONLY=1 RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export CYCLONEDDS_URI='<CycloneDDS><Domain><General><AllowMulticast>false</AllowMulticast></General><Discovery><ParticipantIndex>auto</ParticipantIndex><Peers><Peer Address="127.0.0.1"/></Peers></Discovery></Domain></CycloneDDS>'
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export ROS_LOG_DIR="${audit_root}/reports/navigation_regression_ros_logs"
export GO2_HUMBLE_PROJECT_ROOT="${audit_root}"
audit_logs="$(mktemp -d "${audit_root}/reports/navigation_regressions_XXXXXXXX")"
audit_failed=0
audit_seen_checks=","
audit_selected_checks=""
if [[ "${1:-}" == "--only" && "${2:-}" =~ ^[a-z_,]+$ && $# == 2 ]]; then
  audit_selected_checks=",$2,"
elif [[ $# != 0 ]]; then
  echo "Usage: bash scripts/check_navigation_regressions.sh [--only check_a,check_b]" >&2
  exit 2
fi
run_check() {
  local audit_label="$1"
  shift
  audit_seen_checks="${audit_seen_checks}${audit_label},"
  if [[ -n "${audit_selected_checks}" && "${audit_selected_checks}" != *",${audit_label},"* ]]; then
    return
  fi
  local audit_status=0
  "$@" > "${audit_logs}/${audit_label}.log" 2>&1 || audit_status=$?
  cat "${audit_logs}/${audit_label}.log"
  # Launch can return zero after a native child segfaults during shutdown.
  # A functional PASS must not hide that process failure.
  if [[ "${audit_status}" != 0 ]] || rg -q 'process has died.*exit code (-[0-9]+|[1-9][0-9]*),|NATIVE_CONTAINER_FAILURE|failed to terminate.*seconds after receiving|^Traceback \(most recent call last\):' "${audit_logs}/${audit_label}.log"; then
    echo "FAIL ${audit_label}: command exit=${audit_status}; inspect ${audit_logs}/${audit_label}.log"
    audit_failed=1
  else
    echo "PASS CHECK ${audit_label}"
  fi
}
export ROS_DOMAIN_ID=90
run_check lio_unit /usr/bin/python3 -m unittest discover -s ros2_ws/src/go2_lio_navigation/test -p 'test_*.py'
run_check navigation_unit /usr/bin/python3 -m unittest discover -s ros2_ws/src/go2_navigation/test -p 'test_*.py'
navigation_native_build="ros2_ws/build/go2_navigation"
if [[ -f ros2_ws/build_fluency/go2_navigation/CTestTestfile.cmake ]]; then
  navigation_native_build="ros2_ws/build_fluency/go2_navigation"
fi
if [[ -n "${GO2_NAV_BUILD_BASE:-}" ]]; then
  navigation_native_build="${GO2_NAV_BUILD_BASE}/go2_navigation"
fi
run_check terrain_grid env ROS_DOMAIN_ID=91 /usr/bin/python3 ros2_ws/src/go2_lio_navigation/test/check_terrain_grid_ros.py
run_check navigation_native ctest --test-dir "${navigation_native_build}" --output-on-failure
run_check native_turn_feedback env ROS_DOMAIN_ID=86 "${navigation_native_build}/test_gait_safety_critic" --gtest_filter=GaitSafetyCritics.PureTurnCommitmentSurvivesReplansAndYieldsToAnActualBlockedSide
run_check supervision /usr/bin/python3 scripts/test_process_supervision.py
perception_native_build="ros2_ws/build/go2_perception"
if [[ -f ros2_ws/build_fluency/go2_perception/test_ground_plane ]]; then
  perception_native_build="ros2_ws/build_fluency/go2_perception"
fi
if [[ -n "${GO2_NAV_BUILD_BASE:-}" ]]; then
  perception_native_build="${GO2_NAV_BUILD_BASE}/go2_perception"
fi
run_check native_ground "${perception_native_build}/test_ground_plane"
run_check near_monitor_gate env ROS_DOMAIN_ID=86 /usr/bin/python3 ros2_ws/src/go2_lio_navigation/test/check_dynamic_safety_ros.py --near-monitor-only
run_check dynamic_safety env ROS_DOMAIN_ID=86 /usr/bin/python3 ros2_ws/src/go2_lio_navigation/test/check_dynamic_safety_ros.py
run_check lio_recovery env ROS_DOMAIN_ID=85 /usr/bin/python3 ros2_ws/src/go2_lio_navigation/test/check_lio_bridge_freshness.py
run_check base_feedback env ROS_DOMAIN_ID=86 /usr/bin/python3 ros2_ws/src/go2_lio_navigation/test/check_base_feedback_ros.py
run_check fault_retry env ROS_DOMAIN_ID=91 /usr/bin/python3 ros2_ws/src/go2_lio_navigation/test/check_fault_retry_ros.py
run_check scan_configuration env ROS_DOMAIN_ID=87 /usr/bin/python3 ros2_ws/src/go2_perception/test/check_scan_configuration_ros.py
run_check scan_alignment env ROS_DOMAIN_ID=89 /usr/bin/python3 ros2_ws/src/go2_perception/test/check_scan_alignment_ros.py
run_check low_return_confirmation env ROS_DOMAIN_ID=84 /usr/bin/python3 ros2_ws/src/go2_perception/test/check_low_return_confirmation_ros.py
run_check near_monitor_launch env ROS_DOMAIN_ID=94 /usr/bin/python3 ros2_ws/src/go2_lio_navigation/test/check_unitree_navigation_ros.py --near-monitor-only
run_check unitree_navigation env ROS_DOMAIN_ID=94 /usr/bin/python3 ros2_ws/src/go2_lio_navigation/test/check_unitree_navigation_ros.py
run_check turn_loop env ROS_DOMAIN_ID=82 /usr/bin/python3 ros2_ws/src/go2_lio_navigation/test/check_loop_closure_integration.py --turn
run_check driving_display env ROS_DOMAIN_ID=95 /usr/bin/python3 ros2_ws/src/go2_lio_navigation/test/check_driving_display_ros.py
run_check stationary_mapping env ROS_DOMAIN_ID=97 /usr/bin/python3 ros2_ws/src/go2_lio_navigation/test/check_stationary_keyframes_ros.py
run_check reference_confirmation env ROS_DOMAIN_ID=98 /usr/bin/python3 ros2_ws/src/go2_lio_navigation/test/check_reference_confirmation_ros.py
run_check reference_clearing env ROS_DOMAIN_ID=98 /usr/bin/python3 ros2_ws/src/go2_lio_navigation/test/check_reference_confirmation_ros.py --clearing
run_check unitree_source_unit env ROS_DOMAIN_ID=90 /usr/bin/python3 -m pytest -q ros2_ws/src/go2_lio_navigation/test/test_unitree_navigation_source.py
run_check memory_freshness env ROS_DOMAIN_ID=89 /usr/bin/python3 ros2_ws/src/go2_lio_navigation/test/check_memory_freshness_ros.py
run_check obstacle_memory env ROS_DOMAIN_ID=87 /usr/bin/python3 ros2_ws/src/go2_lio_navigation/test/check_obstacle_memory_ros.py
run_check obstacle_memory_standalone env ROS_DOMAIN_ID=87 /usr/bin/python3 ros2_ws/src/go2_lio_navigation/test/check_obstacle_memory_ros.py --standalone
run_check mixed_crossing env ROS_DOMAIN_ID=87 /usr/bin/python3 ros2_ws/src/go2_lio_navigation/test/check_obstacle_memory_ros.py --mixed-crossing --fast-crossing
run_check mixed_crossing_standalone env ROS_DOMAIN_ID=87 /usr/bin/python3 ros2_ws/src/go2_lio_navigation/test/check_obstacle_memory_ros.py --mixed-crossing --fast-crossing --standalone
run_check reference_mapping env ROS_DOMAIN_ID=82 /usr/bin/python3 ros2_ws/src/go2_lio_navigation/test/check_environment_mapping_integration.py
run_check obstacle_pipeline env ROS_DOMAIN_ID=83 /usr/bin/python3 ros2_ws/src/go2_navigation/test/check_obstacle_pipeline.py --current-scan-layer
run_check obstacle_pipeline_standalone env ROS_DOMAIN_ID=83 /usr/bin/python3 ros2_ws/src/go2_navigation/test/check_obstacle_pipeline.py --current-scan-layer --standalone
run_check near_goal_cluster env ROS_DOMAIN_ID=83 /usr/bin/python3 ros2_ws/src/go2_navigation/test/check_obstacle_pipeline.py --near-goal-cluster --current-scan-layer
run_check arrival_heading env ROS_DOMAIN_ID=83 /usr/bin/python3 ros2_ws/src/go2_navigation/test/check_obstacle_pipeline.py --arrival-heading --current-scan-layer
run_check open_goal env ROS_DOMAIN_ID=83 /usr/bin/python3 ros2_ws/src/go2_navigation/test/check_obstacle_pipeline.py --open-goal --current-scan-layer
run_check occupied_goal env ROS_DOMAIN_ID=83 /usr/bin/python3 ros2_ws/src/go2_navigation/test/check_obstacle_pipeline.py --occupied-goal --current-scan-layer
run_check dynamic_detour env ROS_DOMAIN_ID=83 /usr/bin/python3 ros2_ws/src/go2_navigation/test/check_obstacle_pipeline.py --dynamic-detour --current-scan-layer
run_check position_arrival env ROS_DOMAIN_ID=83 /usr/bin/python3 ros2_ws/src/go2_navigation/test/check_obstacle_pipeline.py --stable-arrival --standalone
run_check rejected_gait env ROS_DOMAIN_ID=83 /usr/bin/python3 ros2_ws/src/go2_navigation/test/check_obstacle_pipeline.py --rejected-gait --standalone
run_check rear_arrival env ROS_DOMAIN_ID=83 /usr/bin/python3 ros2_ws/src/go2_navigation/test/check_obstacle_pipeline.py --rear-arrival --standalone
run_check lattice_navigation env ROS_DOMAIN_ID=83 /usr/bin/python3 ros2_ws/src/go2_navigation/test/check_obstacle_pipeline.py --lattice --standalone
run_check rear_goals env ROS_DOMAIN_ID=88 /usr/bin/python3 ros2_ws/src/go2_lio_navigation/test/check_return_navigation_ros.py
run_check rear_goals_standalone env ROS_DOMAIN_ID=88 /usr/bin/python3 ros2_ws/src/go2_lio_navigation/test/check_return_navigation_ros.py --standalone
run_check recovery_turn env ROS_DOMAIN_ID=88 /usr/bin/python3 ros2_ws/src/go2_lio_navigation/test/check_return_navigation_ros.py --standalone --recovery-turn
run_check navigation_fluency env ROS_DOMAIN_ID=93 /usr/bin/python3 ros2_ws/src/go2_navigation/test/check_navigation_fluency.py
run_check crossing_steering env ROS_DOMAIN_ID=93 /usr/bin/python3 ros2_ws/src/go2_navigation/test/check_navigation_fluency.py --crossing-steering
run_check smooth_caution env ROS_DOMAIN_ID=93 /usr/bin/python3 ros2_ws/src/go2_navigation/test/check_navigation_fluency.py --smooth-caution
run_check local_trap env ROS_DOMAIN_ID=93 /usr/bin/python3 ros2_ws/src/go2_navigation/test/check_navigation_fluency.py --local-trap
run_check observed_rear env ROS_DOMAIN_ID=93 /usr/bin/python3 ros2_ws/src/go2_navigation/test/check_navigation_fluency.py --observed-rear
run_check multistage_turn env ROS_DOMAIN_ID=93 /usr/bin/python3 ros2_ws/src/go2_navigation/test/check_navigation_fluency.py --multistage-turn
run_check no_memory_fluency env ROS_DOMAIN_ID=93 /usr/bin/python3 ros2_ws/src/go2_navigation/test/check_navigation_fluency.py --no-memory
run_check no_memory_turn env ROS_DOMAIN_ID=93 /usr/bin/python3 ros2_ws/src/go2_navigation/test/check_navigation_fluency.py --no-memory --multistage-turn
run_check corridor_fluency env ROS_DOMAIN_ID=93 /usr/bin/python3 ros2_ws/src/go2_navigation/test/check_navigation_fluency.py --corridor-fluency
run_check unitree_pole env ROS_DOMAIN_ID=93 /usr/bin/python3 ros2_ws/src/go2_navigation/test/check_navigation_fluency.py --unitree-pole
run_check field_walk env ROS_DOMAIN_ID=93 /usr/bin/python3 ros2_ws/src/go2_navigation/test/check_navigation_fluency.py --field-walk
run_check turn_continuity env ROS_DOMAIN_ID=93 /usr/bin/python3 ros2_ws/src/go2_navigation/test/check_navigation_fluency.py --turn-continuity
run_check smoother_transitions env ROS_DOMAIN_ID=96 /usr/bin/python3 ros2_ws/src/go2_navigation/test/check_smoother_transitions_ros.py
if [[ -n "${audit_selected_checks}" ]]; then
  IFS=',' read -r -a audit_requested_checks <<< "${audit_selected_checks}"
  for audit_requested in "${audit_requested_checks[@]}"; do
    if [[ -n "${audit_requested}" && "${audit_seen_checks}" != *",${audit_requested},"* ]]; then
      echo "FAIL unknown check: ${audit_requested}"
      audit_failed=1
    fi
  done
fi
echo "Regression logs: ${audit_logs}; result=${audit_failed}"
exit "${audit_failed}"
