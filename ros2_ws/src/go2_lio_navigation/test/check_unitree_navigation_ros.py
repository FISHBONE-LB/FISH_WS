#!/usr/bin/python3
"""Test the Unitree front end, dynamic scan projection, and dropout in DDS isolation."""

from array import array
from collections import deque
import json
import math
import os
import signal
import subprocess
import sys
import time

import numpy as np
import rclpy
from lifecycle_msgs.srv import GetState
from rcl_interfaces.srv import GetParameters
from nav_msgs.msg import Odometry, OccupancyGrid
from nav2_msgs.srv import ManageLifecycleNodes
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import LaserScan, PointCloud2, PointField
from std_msgs.msg import Bool, Header, String
from unitree_go.msg import SportModeState

from go2_perception.unitree_cloud import ROTATION, TRANSLATION


def native_cloud(stamp, frame, points, offsets):
    data = np.zeros(len(points), dtype={
        'names': ('x', 'y', 'z', 'intensity', 'ring', 'time'),
        'formats': ('<f4', '<f4', '<f4', '<f4', '<u2', '<f4'),
        'offsets': (0, 4, 8, 16, 20, 24), 'itemsize': 32,
    })
    data['x'], data['y'], data['z'] = points.T
    data['time'] = offsets
    fields = [PointField(name=name, offset=data.dtype.fields[name][1], count=1,
                         datatype=PointField.UINT16 if name == 'ring' else PointField.FLOAT32)
              for name in data.dtype.names]
    msg = PointCloud2(header=Header(stamp=stamp, frame_id=frame), fields=fields,
                      height=1, width=len(points), point_step=32, row_step=32*len(points))
    msg.data = array('B', data.tobytes())
    return msg


def main():
    if os.environ.get('ROS_LOCALHOST_ONLY') != '1' or os.environ.get('ROS_DOMAIN_ID') != '94':
        raise SystemExit('Use isolated ROS_DOMAIN_ID=94 and ROS_LOCALHOST_ONLY=1')
    os.environ['CYCLONEDDS_URI'] = (
        '<CycloneDDS><Domain><General><AllowMulticast>false</AllowMulticast></General>'
        '<Discovery><ParticipantIndex>auto</ParticipantIndex><MaxAutoParticipantIndex>40'
        '</MaxAutoParticipantIndex><Peers><Peer Address="127.0.0.1"/></Peers>'
        '</Discovery></Domain></CycloneDDS>')
    rclpy.init()
    node = rclpy.create_node('unitree_navigation_fixture')
    latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
    raw = node.create_publisher(PointCloud2, '/utlidar/cloud', qos_profile_sensor_data)
    body = node.create_publisher(PointCloud2, '/utlidar/cloud_base', qos_profile_sensor_data)
    odom = node.create_publisher(Odometry, '/utlidar/robot_odom', qos_profile_sensor_data)
    sport = node.create_publisher(SportModeState, '/lf/sportmodestate', qos_profile_sensor_data)
    lifecycle = node.create_client(GetState, '/bt_navigator/get_state')
    manager = node.create_client(ManageLifecycleNodes, '/lifecycle_manager_navigation/manage_nodes')
    state = {}
    node.create_subscription(PointCloud2,'/safety/native_near_constraints',
        lambda msg:state.update({'native_constraints':msg}),qos_profile_sensor_data)
    node.create_subscription(PointCloud2,'/safety/remembered_obstacles',
        lambda msg:state.update({'memory':msg}),qos_profile_sensor_data)
    node.create_subscription(PointCloud2,'/visualization/confirmed_obstacle_cells',
        lambda msg:state.update({'display_cells':msg}),qos_profile_sensor_data)
    ray_stamps = deque(maxlen=16)
    def record_segments(msg):
        if msg.header.frame_id!='unitree_lidar_aligned' or not msg.width:return
        fields={f.name:f for f in msg.fields}
        assert set(fields)=={'x','y','z','origin_x','origin_y','origin_z'}
        dtype=np.dtype({'names':['ox','oy','oz'],'formats':['<f4']*3,
            'offsets':[fields[k].offset for k in ('origin_x','origin_y','origin_z')],
            'itemsize':msg.point_step})
        values=np.frombuffer(msg.data,dtype=dtype,count=msg.width)
        state['moving_segments']=bool(np.any(np.abs(values['ox'])>.005))
        ray_stamps.append(msg.header.stamp)
    node.create_subscription(PointCloud2, '/unitree/near_clearance_segments',
        record_segments, 4)
    for name, kind in (
        ('/scan', LaserScan), ('/scan_safety', LaserScan), ('/traversability/local', OccupancyGrid),
        ('/safety/navigation_global', OccupancyGrid), ('/safety/navigation_local', OccupancyGrid),
        ('/lio/localization_valid', Bool), ('/unitree/navigation_source/valid', Bool),
        ('/go2/navigation_motion_enabled', Bool), ('/unitree/navigation_source/status', String),
    ):
        qos = qos_profile_sensor_data if kind is LaserScan else latched
        node.create_subscription(kind, name, lambda message, key=name: state.update({key: message}), qos)
    floor = np.array([(x, y, -.32) for x in np.arange(.5, 4., .08)
                      for y in np.arange(-1.4, 1.45, .08)])
    # A native own-front return lies behind the Unitree sensor+.05 m boundary,
    # but outside the old HAP .19 m boundary. It must not become a body obstacle.
    floor=np.vstack((floor,[[.25,0.,-.10]]))
    obstacle = np.array([(.64, y, z) for y in np.linspace(-.09, .09, 7)
                         for z in np.linspace(-.16, .22, 7)])
    points = np.vstack((floor, obstacle))
    offsets = np.linspace(0., .060, len(points), dtype=np.float32)
    native_points = (points - TRANSLATION) @ ROTATION
    epoch = 1_700_000_000_000_000
    last_scan = 0.
    last_feedback = 0.
    body_velocity = 0.
    position_x=0.
    last_pose_time=time.monotonic()

    def tick(with_obstacle=False, send_cloud=True, reset=False):
        nonlocal last_scan, last_feedback, position_x, last_pose_time
        steady=time.monotonic()
        position_x+=body_velocity*(steady-last_pose_time)
        last_pose_time=steady
        now = node.get_clock().now().nanoseconds - epoch - (5_000_000_000 if reset else 0)
        pose = Odometry(header=Header(stamp=Time(nanoseconds=now).to_msg(), frame_id='odom'),
                        child_frame_id='base_link')
        pose.pose.pose.orientation.w = 1.
        pose.pose.pose.position.x=position_x
        odom.publish(pose)
        if time.monotonic() - last_feedback >= .05:
            feedback = SportModeState()
            feedback.velocity[0] = body_velocity
            sport.publish(feedback)
            last_feedback = time.monotonic()
        if send_cloud and time.monotonic() - last_scan >= .065:
            stamp = Time(nanoseconds=now-60_000_000).to_msg()
            size = len(points) if with_obstacle else len(floor)
            raw.publish(native_cloud(stamp, 'utlidar_lidar', native_points[:size], offsets[:size]))
            # Keep the nearby obstacle exclusively in the raw source.
            body.publish(native_cloud(stamp, 'base_link', floor, offsets[:len(floor)]))
            last_scan = time.monotonic()
        rclpy.spin_once(node, timeout_sec=.005)
        time.sleep(.003)

    def wait_for(predicate, timeout, **kwargs):
        start = time.monotonic()
        while time.monotonic() - start < timeout:
            tick(**kwargs)
            if predicate():
                return time.monotonic() - start
        raise AssertionError({key: getattr(value, 'data', 'received') if not isinstance(
            value, OccupancyGrid) else 'grid received' for key, value in state.items()})

    def valid(name):
        return bool(name in state and state[name].data)

    def matching_scans():
        main_scan, safety = state.get('/scan'), state.get('/scan_safety')
        return main_scan and safety and main_scan.header.stamp == safety.header.stamp

    def anchor_state(value):
        status = state.get('/unitree/navigation_source/status')
        return status is not None and json.loads(status.data).get('stationary_registration') is value

    lifecycle_request = None

    def navigation_active():
        nonlocal lifecycle_request
        if lifecycle_request and lifecycle_request.done():
            response = lifecycle_request.result()
            lifecycle_request = None
            if response.current_state.id == 3:
                return True
        if lifecycle_request is None and lifecycle.service_is_ready():
            lifecycle_request = lifecycle.call_async(GetState.Request())
        return False

    def nearby_hit():
        scan = state.get('/scan_safety')
        return bool(scan and any(.55 < radius < .8 and
                    abs(scan.angle_min + i*scan.angle_increment) < .24
                    for i, radius in enumerate(scan.ranges) if math.isfinite(radius)))

    args = ['ros2', 'launch', 'go2_lio_navigation', 'go2_lio_navigation.launch.py',
            'enable_go2_base:=false', 'use_rviz:=false', 'enable_nav2:=true',
            ]  # Exercise the production default, including clean shutdown.
    monitor_only = '--near-monitor-only' in sys.argv
    if monitor_only:
        args.append('unitree_near_monitor_only:=true')
    process = subprocess.Popen(args, start_new_session=True)
    try:
        wait_for(lambda: matching_scans() and state['/scan'].header.stamp in ray_stamps and
                 valid('/lio/localization_valid') and
                 '/traversability/local' in state and '/go2/navigation_motion_enabled' in state and
                 navigation_active(), 30.)
        assert not valid('/go2/navigation_motion_enabled')
        scan=state['/scan_safety']
        assert len(scan.intensities)==len(scan.ranges)
        wait_for(lambda:'native_constraints' in state and
                 state['native_constraints'].header.frame_id=='odom_lio',2.)
        parameters=node.create_client(GetParameters,'/controller_server/get_parameters')
        wait_for(parameters.service_is_ready,2.)
        required=parameters.call_async(GetParameters.Request(
            names=['FollowPath.execution_safety.unitree_constraints_required',
                   'FollowPath.execution_safety.memory_required']))
        wait_for(required.done,2.)
        assert required.result().values[0].bool_value == (not monitor_only)
        assert required.result().values[1].bool_value
        node.destroy_client(parameters)
        assert 'obstacle_memory' in node.get_node_names()
        wait_for(lambda: 'memory' in state and state['memory'].header.frame_id=='odom_lio'
                 and all('/safety/navigation_'+k in state for k in ('local','global')),5.)
        for service,names,expected in (
            ('/global_costmap/global_costmap/get_parameters',
             ['width','height','rolling_window','resolution','static_layer.map_topic','obstacle_layer.plugin'],
             [10,10,True,.04,'/safety/navigation_global','go2_navigation::CurrentObstacleLayer']),
            ('/local_costmap/local_costmap/get_parameters',
             ['traversability_layer.map_topic','obstacle_layer.plugin'],
             ['/safety/navigation_local','go2_navigation::CurrentObstacleLayer']),
            ('/scan_safety_gate/get_parameters',
             ['memory_required', 'unitree_near_monitor_only'], [True, monitor_only]),
            ('/behavior_server/get_parameters',
             ['spin.execution_safety.memory_required', 'spin.execution_safety.unitree_constraints_required'],
             [True, not monitor_only]),
            ('/planner_server/get_parameters',['GridBased.plugin'],['nav2_smac_planner/SmacPlannerLattice']),
        ):
            client=node.create_client(GetParameters,service)
            wait_for(client.service_is_ready,3.)
            future=client.call_async(GetParameters.Request(names=names));wait_for(future.done,3.)
            for parameter,want in zip(future.result().values,expected):
                got={1:parameter.bool_value,2:parameter.integer_value,3:parameter.double_value,
                     4:parameter.string_value}.get(parameter.type)
                assert got==want,(service,names,got,want)
            node.destroy_client(client)
        print('PASS controller, spin and gate agree on near monitor mode', monitor_only, flush=True)
        print('PASS confirmed obstacle memory, shared 10 m map and current scans',flush=True)
        assert not nearby_hit()
        assert not any(math.isfinite(v) and v<.35 for v in state['/scan_safety'].ranges)
        assert node.count_publishers('/livox/lidar') == 0
        wait_for(lambda: anchor_state(True), 3.)
        body_velocity = .20
        wait_for(lambda: anchor_state(False), 2.)
        wait_for(lambda:state.get('moving_segments',False),2.)
        body_velocity = 0.
        print('PASS stationary reference releases and measured per-ray origins continue during motion', flush=True)
        appeared = wait_for(nearby_hit, .7, with_obstacle=True)
        wait_for(lambda:any(math.isfinite(h) for h in state['/scan_safety'].intensities),
                 .4,with_obstacle=True)
        wait_for(lambda:state['native_constraints'].width>0,.4,with_obstacle=True)
        assert {f.name for f in state['native_constraints'].fields}=={'x','y','evidence_age'}
        wait_for(lambda:state['memory'].width>0,1.5,with_obstacle=True)
        wait_for(lambda:'display_cells' in state and state['display_cells'].width>0,
                 1.5,with_obstacle=True)
        display=state['display_cells']
        assert display.header.frame_id=='odom_lio'
        assert [f.name for f in display.fields]==['x','y','z_min','z_max']
        bounds=np.frombuffer(display.data,dtype='<f4').reshape(-1,4)
        assert np.isfinite(bounds).all() and np.all(bounds[:,3]>=bounds[:,2])
        print('PASS confirmed display cells contain measured height bounds',flush=True)
        removed = wait_for(lambda: not nearby_hit(), .7)
        assert valid('/unitree/navigation_source/valid')
        dropped = wait_for(lambda: not valid('/unitree/navigation_source/valid') and
                           not valid('/lio/localization_valid'), .8, send_cloud=False)
        wait_for(lambda:state['native_constraints'].header.frame_id=='unavailable',
                 .5,send_cloud=False)
        wait_for(lambda: valid('/unitree/navigation_source/valid') and
                 valid('/lio/localization_valid'), 2.)
        assert manager.service_is_ready()
        shutdown = manager.call_async(ManageLifecycleNodes.Request(
            command=ManageLifecycleNodes.Request.SHUTDOWN))
        wait_for(shutdown.done, 12.)
        assert shutdown.result().success
        wait_for(lambda: '/unitree/navigation_source/status' in state and bool(json.loads(
            state['/unitree/navigation_source/status'].data)['fault']), 1.5, reset=True)
        # Status and validity use independent DDS subscriptions; callback order
        # is not a validity guarantee. Require the actual invalidation promptly.
        wait_for(lambda:not valid('/unitree/navigation_source/valid'),.30,reset=True)
        assert process.poll() is None
        print(f'PASS dynamic scan appearance {appeared*1000:.0f} ms, removal {removed*1000:.0f} ms, '
              f'cloud dropout invalidated source and localization in {dropped*1000:.0f} ms')
        print('PASS shared scan stamps, preview inhibit, clock reset, and no HAP publisher')
        print('PASS native near constraints include raw-only returns and invalidate on source loss')
    finally:
        if process.poll() is None:
            process.send_signal(signal.SIGINT)
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
