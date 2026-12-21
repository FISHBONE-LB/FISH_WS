from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, GroupAction, IncludeLaunchDescription, OpaqueFunction
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node, SetRemap
from ament_index_python.packages import get_package_share_directory
from nav2_common.launch import RewrittenYaml
from go2_navigation.terrain_profiles import (
    LIO_GLOBAL_INFLATION_RADIUS,
    apply_lio_speed_limits,
    outdoor_nav2_rewrites,
    uses_rough_terrain_navigation,
)
from go2_navigation.runtime_guard import acquire_navigation_lock
from go2_navigation.safety_geometry import configured_protection
import os
from copy import deepcopy
import math
import tempfile
import yaml
import xml.etree.ElementTree as ET


def _include_nav2(context, nav_to_pose_bt, nav_to_pose_mppi_bt):
    acquire_navigation_lock()
    terrain_mode = LaunchConfiguration('terrain_mode').perform(context)
    controller_mode = LaunchConfiguration('controller_mode').perform(context).lower()
    lio_mode = LaunchConfiguration('lio_mode').perform(context).lower() == 'true'
    use_memory = LaunchConfiguration('use_obstacle_memory').perform(context).lower() == 'true'
    selected_bt = nav_to_pose_mppi_bt if controller_mode == 'mppi' else nav_to_pose_bt
    selected_controller = 'FollowPathMPPI' if controller_mode == 'mppi' else 'FollowPath'
    params_file = LaunchConfiguration('params_file').perform(context)
    with open(params_file, encoding='utf-8') as stream:
        selected_params = yaml.safe_load(stream)
    if lio_mode:
        planner_frequency = 5.0
        position_only = not selected_params['controller_server']['ros__parameters']['goal_checker'].get('check_yaw', True)
        tree = ET.parse(selected_bt)
        for item in tree.iter('LatestGoalPose'):
            item.set('anchor_frame', 'odom_lio')
            if position_only:
                item.set('position_only_approach', 'true')
        tree.find('.//RateController').set('hz', str(planner_frequency))
        recovery = tree.find(".//RecoveryNode[@name='NavigateRecovery']")
        # Let transient occupancy clear while retaining the original goal.
        # Keep the one-second retry cadence and the inner controller limits.
        recovery.set('number_of_retries', '15')
        pipeline = recovery.find('PipelineSequence')
        planning = pipeline.find('RateController/Sequence')
        # A single SE(2) planner owns the route. An occupied goal waits for
        # clearance; never fall back to a 2-D route that cannot fit the body.
        endpoint_tolerance=str(math.sqrt(2.)*.04/2.+1.e-4)
        arrival_tolerance = float(selected_params['controller_server']['ros__parameters']
                                  ['goal_checker']['xy_goal_tolerance'])
        approach_offset = min(.05, arrival_tolerance / 2.) if position_only else 0.
        path_tolerance = str(max(float(endpoint_tolerance), approach_offset + 1.e-6))
        if position_only:
            # Check the clicked XY even when the lattice cell centre is just
            # outside the arrival disk. Perform this preflight once per goal.
            root = tree.find('BehaviorTree')
            root.remove(recovery)
            fallback = ET.SubElement(root, 'Fallback')
            preflight = ET.SubElement(fallback, 'Sequence')
            ET.SubElement(preflight, 'LatestGoalPose', input='{goal}', output='{arrival_goal}',
                          anchor_frame='odom_lio')
            ET.SubElement(preflight, 'GoalReached', goal='{arrival_goal}', global_frame='odom_lio',
                          robot_base_frame='base_link')
            fallback.append(recovery)
            branch = planning.find('Fallback/Sequence/ComputePathToPose/..')
            # Keep the exact approach first, even during recovery. This lets
            # a temporary obstruction clear without changing the destination.
            choices = planning.find('Fallback')
            # Keep planning_goal stable for path identity and completion.
            # Only a new search needs a bearing from the current position.
            # Do not re-anchor the map click when odometry changes.
            reuse = choices.find('Sequence')
            branch.find('ComputePathToPose').set('goal', '{route_goal}')
            commit = branch.find('RememberPlanningGoal')
            branch.remove(commit)
            ET.SubElement(branch, 'ConnectLatticeGoal', candidate='{candidate_path}',
                          goal='{route_goal}', maximum_offset=endpoint_tolerance,
                          path='{exact_path}', connection='{goal_connection}')
            ET.SubElement(branch, 'IsPathValid', path='{goal_connection}',
                          server_timeout='{server_timeout}')
            commit.set('candidate', '{exact_path}')
            branch.append(commit)
            # The alternative uses identical connection and validation checks.
            retry = ET.SubElement(choices, 'RetryArrivalHeading', request='{goal}',
                                  goal='{route_goal}', candidate='{approach_goal}',
                                  approach_offset=str(approach_offset), route='{approach_route}')
            alternative = deepcopy(branch)
            compute = alternative.find('ComputePathToPose')
            compute.tag = 'ComputePathThroughPoses'
            del compute.attrib['goal']
            compute.set('goals', '{approach_route}')
            compute.set('path', '{approach_path}')
            alternative.remove(compute)
            connect = alternative.find('ConnectLatticeGoal')
            connect.set('candidate', '{approach_path}')
            connect.set('goal', '{approach_goal}')
            # A controller stopping 10 cm short of a 5 cm offset could
            # leave the robot outside the original arrival disk. Reserve
            # the offset in the controller tolerance on alternate paths.
            controls = selected_params['controller_server']['ros__parameters']
            controls['approach_checker'] = deepcopy(controls['goal_checker'])
            controls['approach_checker']['xy_goal_tolerance'] = arrival_tolerance - approach_offset
            controls['goal_checker_plugins'].append('approach_checker')
            for sequence, checker in ((branch, 'goal_checker'), (alternative, 'approach_checker')):
                ET.SubElement(sequence, 'SetBlackboard', output_key='arrival_checker', value=checker)
            if use_memory:
                # A position-only approach can rotate or shift the endpoint
                # by approach_offset. Only veto when none of these poses fits.
                front, rear, width = configured_protection(params_file)
                area = ET.Element('GoalAreaAvailable', goal='{planning_goal}',
                                  length=str(min(front, rear)), width=str(width),
                                  offset=str(approach_offset))
                planning.insert(list(planning).index(choices), area)
                # Wake the original action on fresh clearance, without waiting
                # out the entire one-second recovery or bypassing validation.
                wake = deepcopy(area)
                wake.set('wait_if_blocked', 'true')
                recovery.find("ReactiveFallback[@name='RecoveryFallback']").insert(1, wake)
                # Give a confirmed obstruction its own bounded wait even
                # on the last shared retry. Halt the entire pipeline first,
                # including FollowPath. On clearance rerun all validators.
                recovery.remove(pipeline)
                hold = ET.Element('RecoveryNode', name='GoalClearanceRecovery',
                                  number_of_retries='1')
                recovery.insert(0, hold)
                hold.append(pipeline)
                interruptible = ET.SubElement(hold, 'ReactiveFallback')
                ET.SubElement(interruptible, 'GoalUpdated')
                reserve = deepcopy(wake)
                reserve.set('reserve_for', '{goal}')
                interruptible.append(reserve)
            # Reuse a healthy path first. For a fresh off-axis goal, try a
            # checked pivot and straight approach before imposing a lattice
            # heading. A blocked sweep falls through to the regular planner.
            nearby = ET.Element('Sequence')
            ET.SubElement(nearby, 'ShortArrivalPath', goal='{planning_goal}', candidate='{short_path}')
            ET.SubElement(nearby, 'IsPathValid', path='{short_path}', server_timeout='{server_timeout}')
            accept = deepcopy(commit)
            accept.set('candidate', '{short_path}')
            nearby.append(accept)
            ET.SubElement(nearby, 'SetBlackboard', output_key='arrival_checker', value='goal_checker')
            # After truncating away travelled poses, recheck a substantial
            # detour against the latest costmap. If the shortcut is blocked,
            # validate and retain the original route instead of dropping it.
            old_valid = reuse.find('IsPathValid')
            reuse.remove(old_valid)
            shorten = ET.SubElement(reuse, 'Fallback')
            shortcut = deepcopy(nearby)
            shortcut.find('ShortArrivalPath').set('remaining', '{validation_path}')
            shorten.append(shortcut)
            shorten.append(old_valid)
            choices.insert(list(choices).index(branch), nearby)
            # The confirmed grid can clear one costmap update before the
            # planner. A direct sweep may have just failed against the old
            # grid while the subsequent lattice search sees a free route.
            # Recheck before handing that first curved route to FollowPath.
            # Keep the lattice result intact if the sweep is still blocked.
            choose_route = ET.Element('Fallback')
            choose_route.append(deepcopy(nearby))
            use_lattice = ET.SubElement(choose_route, 'Sequence')
            for child in list(branch)[1:]:
                branch.remove(child)
                use_lattice.append(child)
            branch.append(choose_route)
            # A different arrival heading does not require visiting a
            # fixed waypoint. Ask the same footprint planner for one leg
            # first, retaining the old staged manoeuvre as the last resort.
            retries = ET.SubElement(retry, 'Fallback')
            single = ET.Element('ComputePathToPose', server_timeout='1000',
                                goal='{approach_goal}', path='{approach_path}', planner_id='GridBased')
            # Recheck the short straight sweep after the alternative search.
            # The exact lattice search already failed this tick. Repeating
            # it here delays an available route and can race the next map.
            for planner in (single, compute):
                staged = ET.SubElement(retries, 'Sequence')
                staged.append(planner)
                prefer_direct = ET.SubElement(staged, 'Fallback')
                prefer_direct.append(deepcopy(nearby))
                checked = deepcopy(alternative)
                checked.insert(0, ET.Element('IsPathValid', path='{approach_path}',
                                             server_timeout='{server_timeout}'))
                prefer_direct.append(checked)
            search = ET.SubElement(choices, 'Sequence')
            ET.SubElement(search, 'LatestGoalPose', input='{planning_goal}', output='{route_goal}',
                          anchor_frame='odom_lio', position_only_approach='true', refresh_bearing='true')
            attempts = ET.SubElement(search, 'Fallback')
            for option in (branch, retry):
                choices.remove(option)
                attempts.append(option)
            if use_memory:
                # A feasible centre and a clear perimeter do not rule out
                # an occupied cell wholly inside a particular body pose.
                def check_arrival(goal, path=None):
                    check = deepcopy(area)
                    check.set('check_heading', 'true')
                    check.set('goal', goal)
                    if path:
                        check.set('arrival_path', path)
                    return check

                # Check the actual terminal pose, including any permitted
                # offset, before committing a candidate or reusing a route.
                for seq in choices.iter('Sequence'):
                    remember = seq.find('RememberPlanningGoal')
                    if remember is not None:
                        seq.insert(list(seq).index(remember), check_arrival(
                            '{planning_goal}', remember.get('candidate')))
                    compute_one = seq.find('ComputePathToPose')
                    if compute_one is not None:
                        seq.insert(list(seq).index(compute_one),
                                   check_arrival(compute_one.get('goal')))
                    compute_two = seq.find('ComputePathThroughPoses')
                    if compute_two is not None:
                        seq.insert(list(seq).index(compute_two), check_arrival('{approach_goal}'))
                reuse.insert(1, check_arrival('{planning_goal}', '{path}'))
            pipeline.find('.//FollowPath').set('goal_checker_id', '{arrival_checker}')
        for item in tree.iter('CanReusePath'):
            item.set('endpoint_tolerance',path_tolerance)
        ET.SubElement(pipeline, 'PathEndsAtGoal', path='{path}', goal='{planning_goal}',
                      endpoint_tolerance=path_tolerance)
        ET.SubElement(pipeline, 'GoalReached', goal='{planning_goal}',
                      global_frame='odom_lio', robot_base_frame='base_link')
        # Keep the shared bounded wait/checked-turn recovery. Replacing it
        # with a 200 ms success delay retried occupied exact/staging goals
        # repeatedly and could never turn out of a stalled heading.
        with tempfile.NamedTemporaryFile(mode='wb', prefix='go2_anchored_goal_',
                                         suffix='.xml', delete=False) as stream:
            tree.write(stream, encoding='utf-8', xml_declaration=True)
            selected_bt = stream.name
    # Loading the unused MPPI optimizer also constructs its critics, buffers and
    # trajectory generator during a DWB startup. Keep the actual ROS list type.
    selected_params['controller_server']['ros__parameters']['controller_plugins'] = [
        selected_controller]
    # Candidate checks and global clearance share the configured physical body.
    # Local trajectory scoring still uses points plus exact execution arcs.
    if lio_mode:
        front, rear, half_width = configured_protection(params_file)
        default_params = os.path.join(get_package_share_directory('go2_navigation'),
                                      'config', 'nav2_params.yaml')
        if os.path.samefile(params_file, default_params):
            apply_lio_speed_limits(selected_params, selected_controller)
        # Lattice checks the oriented physical rectangle along each primitive.
        global_map = selected_params['global_costmap']['global_costmap']['ros__parameters']
        global_map['footprint'] = str([
            [front, half_width], [front, -half_width],
            [-rear, -half_width], [-rear, half_width]])
        global_map['footprint_padding'] = 0.0
        # Preserve a usable centreline between 50 cm walls after the 35 cm
        # hard clearance band is rasterized, even when the walls straddle cells.
        global_map['resolution'] = 0.04
        inflation = global_map['inflation_layer']
        inflation['inflation_radius'] = max(
            float(inflation['inflation_radius']), LIO_GLOBAL_INFLATION_RADIUS)
        controller = selected_params['controller_server']['ros__parameters'][selected_controller]
        if controller_mode == 'dwb':
            # The immediate path can turn away from the final goal to pass a
            # person. Prefer tracking that detour to closing the goal distance.
            from go2_navigation.terrain_profiles import lio_dwb_tuning
            controller.update(lio_dwb_tuning())
        # Keep action polling below the 200 ms replan period.
        navigator = selected_params['bt_navigator']['ros__parameters']
        navigator['bt_loop_duration'] = 50
        # Even a successful approach path cannot complete navigation until
        # the actual base is within the original click's configured radius.
        navigator['goal_reached_tol'] = arrival_tolerance if position_only else arrival_tolerance + .025
        planner = selected_params['planner_server']['ros__parameters']
        planner['expected_planner_frequency'] = planner_frequency
        from go2_navigation.lattice_profile import lattice_parameters
        planner['GridBased'] = lattice_parameters(get_package_share_directory('go2_navigation'))
        planner['planner_plugins'] = ['GridBased']
        controller.update({
            'execution_safety.enabled': True,
            'execution_safety.memory_required': use_memory,
            'execution_safety.point_model': (front, rear, half_width) == (0., 0., 0.),
            'execution_safety.body_front': front,
            'execution_safety.body_rear': rear,
            'execution_safety.body_half_width': half_width,
            'execution_safety.minimum_translation': controller.get('gait_min_translation', .22),
            'execution_safety.raw_sensor_x': float(LaunchConfiguration('sensor_x').perform(context)),
            'execution_safety.unitree_constraints_required':
                (LaunchConfiguration('lidar_source').perform(context) == 'unitree' and
                 LaunchConfiguration('unitree_near_monitor_only', default='false').perform(context) != 'true'),
        })
        behavior = selected_params['behavior_server']['ros__parameters']
        behavior['spin']['plugin'] = 'go2_navigation::CheckedSpin'
        for key, value in controller.items():
            if key.startswith('execution_safety.'):
                behavior['spin.' + key] = value
    with tempfile.NamedTemporaryFile(mode='w', prefix='go2_selected_controller_',
                                     suffix='.yaml', delete=False) as stream:
        yaml.safe_dump(selected_params, stream, sort_keys=False)
        selected_params_file = stream.name
    rewrites = {'default_nav_to_pose_bt_xml': selected_bt}
    if LaunchConfiguration('mapping_mode').perform(context).lower() == 'true':
        # During online mapping slam_toolbox initially publishes only the small
        # observed rectangle.  A map-sized global costmap rejects a nearby goal
        # just beyond that rectangle before the next map expansion.  Keep the
        # static SLAM layer, but use a robot-centred window while mapping.
        rewrites.update({
            'global_costmap.global_costmap.ros__parameters.rolling_window': 'true',
            # Operator-selected 10 m field: 5 m from the robot to each edge.
            'global_costmap.global_costmap.ros__parameters.width': '10',
            'global_costmap.global_costmap.ros__parameters.height': '10',
        })
    if uses_rough_terrain_navigation(terrain_mode):
        rewrites.update(outdoor_nav2_rewrites())

    if lio_mode:
        # FAST-LIO owns the continuous local frame. Loop closure only changes
        # map->odom_lio, so the local controller never receives a pose jump.
        rewrites.update({
            'local_costmap.local_costmap.ros__parameters.global_frame': 'odom_lio',
            # Planning and control share the continuous local odometry frame.
            'global_costmap.global_costmap.ros__parameters.global_frame': 'odom_lio',
            'bt_navigator.ros__parameters.global_frame': 'odom_lio',
            'global_costmap.global_costmap.ros__parameters.rolling_window': 'true',
            # Both planners see the current raw scan, without a deskew/map delay.
            'global_costmap.global_costmap.ros__parameters.obstacle_layer.scan.topic':
                '/scan_safety',
            'local_costmap.local_costmap.ros__parameters.obstacle_layer.scan.topic':
                '/scan_safety',
            'local_costmap.local_costmap.ros__parameters.traversability_layer.enabled': 'true',
            'global_costmap.global_costmap.ros__parameters.static_layer.map_topic':
                '/traversability/global',
            'global_costmap.global_costmap.ros__parameters.static_layer.subscribe_to_updates':
                'false',
            'behavior_server.ros__parameters.global_frame': 'odom_lio',
        })
        # Always replace the scan layer with the latest acquisition. Turning
        # off the memory node must not resurrect a second accumulating layer.
        rewrites.update({
            # Keep only fresh scan marks regardless of whether the optional
            # memory node is enabled.
            'local_costmap.local_costmap.ros__parameters.obstacle_layer.plugin':
                'go2_navigation::CurrentObstacleLayer',
            'global_costmap.global_costmap.ros__parameters.obstacle_layer.plugin':
                'go2_navigation::CurrentObstacleLayer',
            'local_costmap.local_costmap.ros__parameters.obstacle_layer.scan.clearing': 'false',
            'global_costmap.global_costmap.ros__parameters.obstacle_layer.scan.clearing': 'false',
            # Keep just the newest scan. A fresh scan replaces its old
            # marks immediately, and the separate update-rate watchdog
            # still reports a stalled sensor.
            'local_costmap.local_costmap.ros__parameters.obstacle_layer.scan.observation_persistence': '0.0',
            'global_costmap.global_costmap.ros__parameters.obstacle_layer.scan.observation_persistence': '0.0',
            'local_costmap.local_costmap.ros__parameters.obstacle_layer.scan.expected_update_rate': '0.25',
            'global_costmap.global_costmap.ros__parameters.obstacle_layer.scan.expected_update_rate': '0.25',
        })
        rewrites.update({
            'local_costmap.local_costmap.ros__parameters.traversability_layer.map_topic':
                '/safety/navigation_local' if use_memory else '/traversability/local',
            'global_costmap.global_costmap.ros__parameters.static_layer.map_topic':
                '/safety/navigation_global' if use_memory else '/traversability/global',
        })

    configured_params = RewrittenYaml(
        source_file=selected_params_file,
        root_key='',
        param_rewrites=rewrites,
        convert_types=True,
    )

    # Humble's navigation_launch.py embeds this value in a PythonExpression.
    # Canonical Python booleans avoid its `not true` lowercase parsing failure.
    use_composition = (
        'True'
        if LaunchConfiguration('use_composition').perform(context).lower() == 'true'
        else 'False'
    )
    container_name = 'nav2_container'
    container = Node(
        condition=IfCondition(use_composition),
        name=container_name,
        package='rclcpp_components',
        executable='component_container_isolated',
        parameters=[configured_params, {
            'use_sim_time': LaunchConfiguration('use_sim_time'),
            'autostart': LaunchConfiguration('autostart'),
        }],
        arguments=['--ros-args', '--log-level', LaunchConfiguration('log_level')],
        remappings=[('/tf', 'tf'), ('/tf_static', 'tf_static')],
        output='screen',
    )

    navigation = IncludeLaunchDescription(
        PythonLaunchDescriptionSource([
            os.path.join(get_package_share_directory(
                'nav2_bringup'), 'launch', 'navigation_launch.py')
        ]),
        launch_arguments={
            'params_file': configured_params,
            'use_sim_time': LaunchConfiguration('use_sim_time'),
            'autostart': LaunchConfiguration('autostart'),
            'use_composition': use_composition,
            'container_name': container_name,
            'use_respawn': 'False',
            # Dynamic traversability grids make StaticLayer report a resize at
            # every update. Keep the default terminal useful while allowing
            # callers to restore INFO during Nav2 debugging.
            'log_level': LaunchConfiguration('log_level'),
        }.items(),
    )
    # Behaviors and the controller must enter the SAME smoother input. Otherwise
    # idle smoother zeros can alternate with direct behavior cmd_vel commands.
    return [GroupAction([SetRemap(src='behavior_server:cmd_vel', dst='cmd_vel_nav'), container, navigation])]


def generate_launch_description():
    # 创建LaunchDescription对象
    ld = LaunchDescription()

    # 设置配置文件路径
    navigation_share = get_package_share_directory('go2_navigation')
    nav2_config = os.path.join(navigation_share, 'config', 'nav2_params.yaml')
    nav_to_pose_bt = os.path.join(
        navigation_share, 'config', 'navigate_w_replanning_and_recovery.xml')
    nav_to_pose_mppi_bt = os.path.join(
        navigation_share, 'config', 'navigate_w_replanning_and_recovery_mppi.xml')

    # 添加launch动作
    ld.add_action(DeclareLaunchArgument('use_sim_time', default_value='false'))
    ld.add_action(DeclareLaunchArgument('params_file', default_value=nav2_config))
    ld.add_action(DeclareLaunchArgument('autostart', default_value='true'))
    ld.add_action(DeclareLaunchArgument('use_obstacle_memory', default_value='false'))
    ld.add_action(DeclareLaunchArgument('lidar_source',default_value='hap',choices=['hap','unitree']))
    ld.add_action(DeclareLaunchArgument('unitree_near_monitor_only', default_value='false',
                                        choices=['true', 'false']))
    ld.add_action(DeclareLaunchArgument(
        'use_composition', default_value='true',
        description='Run Nav2 servers in one isolated component container'))
    ld.add_action(DeclareLaunchArgument('log_level', default_value='warn'))
    ld.add_action(DeclareLaunchArgument(
        'mapping_mode', default_value='false',
        description='Use a rolling global costmap while the SLAM map is growing'))
    ld.add_action(DeclareLaunchArgument(
        'terrain_mode', default_value='indoor',
        choices=['indoor', 'outdoor', 'gravel'],
        description='Indoor, outdoor hard surface, or gravel/grass rough terrain'))
    ld.add_action(DeclareLaunchArgument(
        'lio_mode', default_value='false',
        description='Use odom_lio, traversability grids, and SmacPlanner2D'))
    ld.add_action(DeclareLaunchArgument(
        'hap_x', default_value='0.14', description='HAP x position in base_link (metres)'))
    ld.add_action(DeclareLaunchArgument(
        'sensor_x', default_value=LaunchConfiguration('hap_x'),
        description='Active LiDAR x position in base_link (metres)'))
    ld.add_action(DeclareLaunchArgument(
        'controller_mode', default_value='dwb', choices=['dwb', 'mppi'],
        description='Primary local controller behind RotationShim'))
    # Humble 的 navigation_launch.py 包含 controller/smoother/planner/
    # behavior/bt/waypoint/velocity_smoother 及生命周期管理器。
    ld.add_action(OpaqueFunction(
        function=_include_nav2, args=[nav_to_pose_bt, nav_to_pose_mppi_bt]))

    return ld
