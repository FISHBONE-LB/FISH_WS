#!/usr/bin/env python3
"""Real Nav2 controller/smoother/safety chain in a localhost-only synthetic world.

No go2_base, Unitree RPC, real sensor, or robot-domain node is started.
"""
import json
import math
import os
from pathlib import Path
import signal
import sys
import subprocess
import tempfile
import time

if os.environ.get('ROS_DOMAIN_ID') != '93' or os.environ.get('ROS_LOCALHOST_ONLY') != '1':
    raise SystemExit('Requires ROS_DOMAIN_ID=93 and ROS_LOCALHOST_ONLY=1')
os.environ['CYCLONEDDS_URI'] = (
    '<CycloneDDS><Domain><General><AllowMulticast>false</AllowMulticast></General>'
    '<Discovery><ParticipantIndex>auto</ParticipantIndex><Peers>'
    '<Peer Address="127.0.0.1"/></Peers></Discovery></Domain></CycloneDDS>')

import numpy as np
import rclpy
from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import PolygonStamped, PoseStamped, TransformStamped, Twist
from lifecycle_msgs.msg import Transition
from lifecycle_msgs.srv import ChangeState
from nav2_msgs.action import FollowPath
from nav_msgs.msg import OccupancyGrid, Odometry
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from sensor_msgs.msg import LaserScan, PointCloud2
from sensor_msgs_py.point_cloud2 import create_cloud_xyz32
from std_msgs.msg import Header, String
from tf2_ros import TransformBroadcaster
from go2_navigation.safety_geometry import configured_protection
import yaml


if '--unitree-pole' in sys.argv or '--field-walk' in sys.argv:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'go2_lio_navigation/test'))
    from check_unitree_navigation_ros import native_cloud
    from go2_perception.unitree_cloud import ROTATION, TRANSLATION


class World(Node):
    def __init__(self):
        super().__init__('navigation_fluency_world')
        self.front, self.rear, self.half_width = configured_protection()
        self.x = self.y = self.yaw = 0.
        self.command = Twist()
        self.scan_enabled = True
        self.rear_scan_enabled = True
        self.rear_floor_enabled = False
        self.rear_floor_corrupt = False
        self.scan_extra = []
        self.crossing = None
        self.yaw_gait_deadband = 0.
        self.unexecuted_yaw_direction = 0.
        self.points = np.empty((0, 2))
        self.history, self.modes, self.gate_diagnostics, self.trajectory_diagnostics = [], [], [], []
        self.body_footprint = None
        self.tf = TransformBroadcaster(self)
        self.odom = self.create_publisher(Odometry, '/odom', 1)
        self.scan = self.create_publisher(LaserScan, '/scan_safety', qos_profile_sensor_data)
        self.unitree = '--unitree-pole' in sys.argv or '--field-walk' in sys.argv
        if self.unitree:
            self.native = self.create_publisher(PointCloud2, '/utlidar/cloud', qos_profile_sensor_data)
            self.body = self.create_publisher(PointCloud2, '/utlidar/cloud_base', qos_profile_sensor_data)
        self.raw_cloud = self.create_publisher(PointCloud2, '/livox/lidar', qos_profile_sensor_data)
        self.memory = (None if '--no-memory' in sys.argv else self.create_publisher(
            PointCloud2, '/safety/remembered_obstacles', qos_profile_sensor_data))
        self.map = self.create_publisher(OccupancyGrid, '/test/fluency_map',
                                        QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.create_subscription(Twist, '/cmd_vel_guarded', self.on_command, qos_profile_sensor_data)
        self.create_subscription(String, '/navigation/controller_diagnostics',
                                 lambda m: self.modes.append(json.loads(m.data)), qos_profile_sensor_data)
        self.create_subscription(String, '/navigation/trajectory_diagnostics',
                                 lambda m: self.trajectory_diagnostics.append(json.loads(m.data)),
                                 qos_profile_sensor_data)
        self.create_subscription(String, '/safety/motion_diagnostics',
                                 lambda m: self.gate_diagnostics.append(json.loads(m.data)),
                                 qos_profile_sensor_data)
        self.create_subscription(PolygonStamped, '/safety/body_footprint',
                                 lambda m: setattr(self, 'body_footprint', m), qos_profile_sensor_data)
        self.action = ActionClient(self, FollowPath, '/follow_path')
        self.last = time.monotonic()
        self.next_scan = 0.
        self.create_timer(.02, self.step)

    def on_command(self, message):
        self.command = message
        self.history.append((time.monotonic(), self.x, self.y, self.yaw,
                             message.linear.x, message.angular.z))

    def corridor(self, width, yaw=.18):
        # Let the preceding goal's smoother finish at its old pose. Teleporting
        # first lets its residual velocity move the new tight-turn fixture.
        self.wait(.35)
        self.x, self.y, self.yaw = 0., 0., yaw
        self.command = Twist()
        self.points = np.array([(x, sign * width / 2.) for x in np.arange(.8, 2.81, .02)
                                for sign in (-1., 1.)])
        self.publish_map()

    def publish_map(self, block_robot=False):
        m = OccupancyGrid()
        m.header.frame_id = 'odom_lio'
        m.header.stamp = self.get_clock().now().to_msg()
        m.info.resolution, m.info.width, m.info.height = .04, 200, 150
        m.info.origin.position.x, m.info.origin.position.y = -2., -3.
        m.info.origin.orientation.w = 1.
        grid = np.zeros((150, 200), dtype=np.int8)
        for x, y in self.points:
            ix, iy = int(math.floor((x + 2.) / .04)), int(math.floor((y + 3.) / .04))
            if 0 <= ix < 200 and 0 <= iy < 150:
                grid[iy, ix] = 100
        if block_robot:
            # Make the current centre lethal in the planner without adding
            # any return to the simulated physical scene.
            grid[74:77, 49:52] = 100
        m.data = grid.ravel().tolist()
        self.map.publish(m)

    def step(self):
        now = time.monotonic()
        dt = min(.05, now - self.last)
        self.last = now
        self.x += self.command.linear.x * math.cos(self.yaw) * dt
        self.y += self.command.linear.x * math.sin(self.yaw) * dt
        effective_yaw = (0. if abs(self.command.linear.x) < .05 and
                         abs(self.command.angular.z) < self.yaw_gait_deadband
                         else self.command.angular.z)
        if (abs(self.command.linear.x)<.05 and
                effective_yaw*self.unexecuted_yaw_direction>0.):
            effective_yaw=0.
        self.yaw += effective_yaw * dt
        stamp = (self.get_clock().now() - rclpy.duration.Duration(seconds=.04)).to_msg()
        tf = TransformStamped()
        tf.header.frame_id, tf.child_frame_id, tf.header.stamp = 'odom_lio', 'base_link', stamp
        tf.transform.translation.x, tf.transform.translation.y = self.x, self.y
        tf.transform.rotation.z, tf.transform.rotation.w = math.sin(self.yaw / 2), math.cos(self.yaw / 2)
        self.tf.sendTransform(tf)
        odom = Odometry()
        odom.header, odom.child_frame_id = tf.header, 'base_link'
        odom.pose.pose.position.x, odom.pose.pose.position.y = self.x, self.y
        odom.pose.pose.orientation = tf.transform.rotation
        odom.twist.twist.linear.x = self.command.linear.x
        odom.twist.twist.angular.z = effective_yaw
        self.odom.publish(odom)
        if now >= self.next_scan:
            self.next_scan = now + 1. / 15.
            self.raw_cloud.publish(create_cloud_xyz32(
                Header(stamp=stamp, frame_id='livox_frame'),
                [(2., 0., 0.), (2., .05, .10), (2., -.05, -.10)]))
            if self.memory is not None:
                remembered = []
                if '--field-walk' in sys.argv:
                    remembered = [(float(x), float(y), .25) for x, y in self.points]
                self.memory.publish(create_cloud_xyz32(
                    Header(stamp=stamp, frame_id='odom_lio'), remembered))
            if not self.scan_enabled:
                return
            scan = LaserScan()
            scan.header.frame_id, scan.header.stamp = 'base_link', stamp
            scan.angle_min, scan.angle_max = -math.pi, math.pi
            scan.angle_increment = math.pi / 720
            scan.range_min, scan.range_max = .10, 5.50
            ranges = np.full(1441, np.inf)
            if len(self.points):
                dx, dy = self.points[:, 0] - self.x, self.points[:, 1] - self.y
                bx = math.cos(self.yaw) * dx + math.sin(self.yaw) * dy
                by = -math.sin(self.yaw) * dx + math.cos(self.yaw) * dy
                # Check actual padded body, independent of the Nav2 map grid.
                assert not np.any((bx < self.front - 1.e-3) & (bx > -self.rear + 1.e-3) &
                                  (np.abs(by) < self.half_width - 1.e-3)), (
                    'Synthetic body intersects a wall', self.x, self.y, self.yaw)
                indices = np.rint((np.arctan2(by, bx) + math.pi) / scan.angle_increment).astype(int)
                np.minimum.at(ranges, np.clip(indices, 0, 1440), np.hypot(bx, by))
            if self.unitree:
                # Same visible post in the independent L1 input and the scan.
                # Distant returns provide enough factory correspondences.
                body = np.array([(3., y, 0.) for y in np.linspace(-1., 1., 64)])
                if len(self.points):
                    body = np.vstack((body, np.column_stack((bx, by, np.zeros(len(bx))))))
                times = np.linspace(0., .06, len(body))
                self.native.publish(native_cloud(stamp, 'utlidar_lidar',
                                                 (body - TRANSLATION) @ ROTATION, times))
                self.body.publish(native_cloud(stamp, 'base_link', body, times))
            if not self.rear_scan_enabled:
                angles=scan.angle_min+np.arange(len(ranges))*scan.angle_increment
                ranges[np.cos(angles)<-math.cos(.75)]=np.nan
            scan.ranges = ranges.tolist()
            for x, y in self.scan_extra:
                i = int(round((math.atan2(y, x) + math.pi) / scan.angle_increment))
                scan.ranges[i] = min(scan.ranges[i], math.hypot(x, y))
            floor = np.full(len(ranges), np.nan)
            if self.crossing:
                start, x, side, lateral = self.crossing
                dx = x - self.x
                for offset in (-.08, -.04, 0., .04, .08):
                    dy = side * (lateral - .80 * (now - start)) + offset - self.y
                    bx = math.cos(self.yaw) * dx + math.sin(self.yaw) * dy
                    by = -math.sin(self.yaw) * dx + math.cos(self.yaw) * dy
                    assert (bx > self.front or bx < -self.rear or abs(by) > self.half_width), (
                        'Synthetic body intersects crossing', bx, by)
                    i = round((math.atan2(by, bx) + math.pi) / scan.angle_increment)
                    distance = math.hypot(bx, by)
                    if distance < scan.ranges[i]:
                        scan.ranges[i] = distance
                        floor[i] = .55
            if self.rear_floor_enabled:
                angles = scan.angle_min + np.arange(len(ranges))*scan.angle_increment
                # Synthetic measured floor endpoints in the same scan. Do not
                # encode unknown (NaN) or occupied bins as observed floor.
                floor[(np.cos(angles)<-math.cos(.75)) & np.isposinf(ranges)] = (
                    2.0 if self.rear_floor_corrupt else -2.0)
            scan.intensities = floor.tolist()
            self.scan.publish(scan)

    def until(self, predicate, timeout=10.):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            rclpy.spin_once(self, timeout_sec=.01)
            if predicate():
                return
        raise AssertionError(('Timed out', self.x, self.y, self.yaw,
                              self.gate_diagnostics[-1:] or None, self.modes[-1:] or None))

    def wait(self, seconds):
        end = time.monotonic() + seconds
        self.until(lambda: time.monotonic() >= end, seconds + 2.)

    def lifecycle(self, node, transition):
        client = self.create_client(ChangeState, node + '/change_state')
        self.until(client.service_is_ready)
        req = ChangeState.Request()
        req.transition.id = transition
        future = client.call_async(req)
        self.until(future.done)
        assert future.result().success, (node, transition)

    def follow(self, target=2.20, jitter=0., waves=1.):
        request = FollowPath.Goal()
        request.controller_id, request.goal_checker_id = 'FollowPath', 'goal_checker'
        request.path.header.frame_id = 'odom_lio'
        for x in np.linspace(0., target, 80):
            p = PoseStamped()
            p.header = request.path.header
            p.pose.position.x, p.pose.orientation.w = float(x), 1.
            p.pose.position.y = jitter*math.sin(waves*math.pi*x/target)
            request.path.poses.append(p)
        future = self.action.send_goal_async(request)
        self.until(future.done)
        handle = future.result()
        assert handle.accepted
        return handle.get_result_async()


def check_unitree_pole(world, log_dir):
    metrics = []
    for side in (-1., 1.):
        world.corridor(8., yaw=0.)
        world.points = np.array([(1.4 + .025*math.cos(a), .025*math.sin(a))
                                 for a in np.linspace(0., 2.*math.pi, 12, endpoint=False)])
        world.publish_map()
        world.wait(.6)
        first = len(world.history)
        initial = len(world.gate_diagnostics)
        result = world.follow(target=2.8, jitter=.32*side)
        world.until(result.done, 18.)
        assert result.result().status == 4, ('post arrival', world.x, world.y)
        passing = [r for r in world.history[first:] if .65 < r[1] < 2.1]
        assert passing and any(d.get('unitree_near_returns', 0) > 0
                               for d in world.gate_diagnostics[initial:]), 'Missing L1 constraints'
        speed = (passing[-1][1] - passing[0][1]) / (passing[-1][0] - passing[0][0])
        stops = sum(abs(r[4]) < .01 and abs(r[5]) < .01 for r in passing)
        metrics.append(dict(side=side, mean_forward_mps=speed, stopped_samples=stops))
        print('Unitree post passage', metrics[-1], flush=True)
        assert speed > .30 and stops == 0, metrics
    if '--field-walk' in sys.argv:
        assert world.gate_diagnostics and not world.gate_diagnostics[-1]['unitree_near_braking']
        world.corridor(8., yaw=0.)
        world.wait(.6)
        first = len(world.history)
        result = world.follow(target=3.6)
        world.until(result.done, 15.)
        assert result.result().status == 4
        cruise = [r for r in world.history[first:] if .8 < r[1] < 2.5]
        assert len(cruise) >= 40 and min(r[4] for r in cruise) >= .20
        speed = float(np.mean([r[4] for r in cruise]))
        lateral = max(abs(r[2]) for r in cruise)
        assert speed >= .75 and lateral <= .04, (speed, lateral)
        print('PASS monitor-only open cruise after post: %.3f m/s, lateral %.3f m' %
              (speed, lateral), flush=True)
        return
    # Front right/left post inside the independent sensor sweep but
    # outside the yellow rectangle. A short observed retreat opens a turn.
    for side in (-1., 1.):
        yaw = side * 1.8
        world.corridor(8., yaw=yaw)
        c, s = math.cos(yaw), math.sin(yaw)
        world.points = np.array([[.406*c - side*.116*s, .406*s + side*.116*c]])
        world.rear_floor_enabled = True
        world.yaw_gait_deadband = .30
        world.publish_map()
        world.wait(.6)
        first = len(world.history)
        start = time.monotonic()
        result = world.follow(target=1.6)
        world.until(result.done, 18.)
        assert result.result().status == 4, ('turn by post', world.x, world.y, world.yaw)
        rows = world.history[first:]
        moving = next(i for i, r in enumerate(rows) if abs(r[4]) > .10 or abs(r[5]) > .30)
        assert rows[moving][4] < -.10, ('first clear stage must retreat', rows[moving])
        pivot = next(r for r in rows if -side*r[5] > .30 and abs(r[4]) < .05)
        assert pivot[0] - start < 2.5, ('slow turn onset', pivot[0] - start)
        metrics.append(dict(side=side, pivot_start_s=pivot[0] - start,
                            retreat_m=math.hypot(pivot[1], pivot[2])))
        print('Unitree post turn', metrics[-1], flush=True)
    (log_dir / 'unitree_pole.json').write_text(json.dumps(metrics, indent=2) + '\n')


def check_crossing_steering(world):
    # Room to pass behind on either side, then a late conflict in which
    # existing near-field braking must remain available.
    scenarios = [('left', 1., 1.60, 1.), ('right', -1., 1.60, 1.), ('late', 1., 1.45, 1.20)]
    for name, side, ahead, lateral in scenarios:
        world.corridor(8., yaw=0.)
        world.wait(.4)
        result = world.follow(target=4.)
        world.until(lambda: world.x > .85 and world.command.linear.x > .80, 5.)
        start = time.monotonic()
        world.crossing = (start, world.x + ahead, side, lateral)
        before = len(world.trajectory_diagnostics)
        world.wait(2.4)
        world.crossing = None
        rows = [r for r in world.history if r[0] >= start]
        turns = [r for r in rows if abs(r[5]) > .12]
        assert any(d.get('crossing_active') and d.get('crossing_options', 0) > 0
                   for d in world.trajectory_diagnostics[before:]), name
        assert turns and turns[0][0] - start < .6 and turns[0][4] >= .75, (name, turns[:1])
        assert turns[0][5] * side > 0., 'Must steer behind the crossing'
        # Integrate using actual packet intervals, including event-driven stops.
        dt = np.diff([r[0] for r in rows])
        speeds = np.array([r[4] for r in rows])
        metrics = dict(turn_s=turns[0][0] - start, turn_mps=turns[0][4],
                       min_mps=speeds.min(), mean_mps=np.average(speeds[:-1], weights=dt),
                       stopped_s=dt[speeds[:-1] < .01].sum())
        print('Crossing', name, json.dumps({k: round(v, 3) for k, v in metrics.items()}),
              flush=True)
        if name != 'late':
            assert speeds.min() >= .22 - 1.e-5, (name, metrics)
        world.until(result.done, 10.)
        assert result.result().status == 4
        route = [r for r in world.history if r[0] >= start]
        assert max(abs(r[3]) for r in route) < math.pi / 2, 'Loop during crossing'
        assert min(np.diff([r[1] for r in route])) >= -1.e-4, 'Lost forward progress'
        print('PASS crossing', name, 'goal reached in %.3f s' % (time.monotonic() - start),
              flush=True)


def check_smooth_caution(world, log_dir):
    """Enter a measured narrow passage from cruise without a clipped speed step."""
    world.corridor(.50,yaw=0.)
    world.x=-1.4;world.publish_map();world.wait(.5)
    first=len(world.history);started=time.monotonic();result=world.follow(target=2.2)
    world.until(result.done,22.)
    assert result.result().status==4,('smooth entry arrival',world.x,world.y,world.yaw)
    rows=np.asarray(world.history[first:])
    approach=rows[(rows[:,1]>-.9)&(rows[:,1]<.9)]
    assert max(approach[:,4])>.70,('must begin with established cruise',max(approach[:,4]))
    peak=int(np.argmax(approach[:,4]));fall=approach[peak:]
    assert min(fall[:,4])>=.38,('entry pause or creep',min(fall[:,4]))
    # Ignore callback-scale timestamp jitter: bound the observed 100 ms
    # window, and verify the complete 0.70 -> 0.45 transition takes time.
    drops=[]
    for row in fall:
        old=fall[(fall[:,0]<=row[0]-.10)&(fall[:,0]>=row[0]-.16)]
        if len(old):drops.append((old[-1,4]-row[4])/(row[0]-old[-1,0]))
    high=fall[fall[:,4]>=.70][-1,0]
    low=fall[(fall[:,0]>high)&(fall[:,4]<=.45)][0,0]
    assert low-high>=.35,('abrupt soft slowdown',low-high)
    assert max(drops)<=1.0,('soft deceleration too sharp',max(drops))
    metric=dict(transition_070_to_045_s=low-high,max_100ms_deceleration_mps2=max(drops),
                minimum_entry_mps=float(min(fall[:,4])),arrival_s=time.monotonic()-started)
    (log_dir/'smooth_caution.json').write_text(json.dumps(metric,indent=2)+'\n')
    print('PASS smooth passage entry: '+json.dumps(metric),flush=True)


def check_local_trap(world, log_dir, observed_floor=False):
    """Rear goal from a narrow entrance: straight retreat opens a safe pivot."""
    world.corridor(.50,yaw=0.)
    world.x=1.0
    if not observed_floor:
        world.points=np.vstack((world.points,[[-1.7,y] for y in np.arange(-2.,2.01,.025)]))
    world.publish_map();world.wait(.5)
    world.rear_scan_enabled=False;world.wait(.3)
    started=time.monotonic();first=len(world.history)
    result=world.follow(target=-.8)
    world.wait(.5)
    assert abs(world.x-1.)<.005,('unobserved rear must hold, not drive deeper',world.x)
    assert abs(world.command.linear.x)<1.e-6
    world.rear_scan_enabled=True
    if observed_floor:
        world.rear_floor_enabled=True
        world.rear_floor_corrupt=True
        world.wait(.3)
        assert abs(world.x-1.)<.005, 'Malformed floor metadata must not authorize retreat'
        world.rear_floor_corrupt=False
    world.until(lambda:world.command.linear.x<-.15,4.)
    # Loss of rear visibility must stop a reverse even though all front
    # sensors remain fresh. Infinity/unseen rear space is not clearance.
    world.rear_scan_enabled=False;lost=time.monotonic()
    world.rear_floor_enabled=False
    world.until(lambda:abs(world.command.linear.x)<1.e-6,.35)
    lost_latency=time.monotonic()-lost
    world.wait(.12);world.rear_scan_enabled=True
    world.rear_floor_enabled=observed_floor
    world.until(lambda:world.command.linear.x<-.15,1.5)
    # A new rear intrusion must stop immediately; it is never cleared for
    # recovery. The synthetic body/wall collision check remains independent.
    world.scan_extra=[(-world.rear+.01,0.)];blocked=time.monotonic()
    world.until(lambda:abs(world.command.linear.x)<1.e-6,.25)
    blocked_latency=time.monotonic()-blocked
    world.wait(.12);world.scan_extra=[]
    world.until(result.done,30.)
    assert result.result().status==4,('local trap arrival',world.x,world.y,world.yaw)
    rows=world.history[first:]
    pivot=next(r for r in rows if abs(r[5])>.30 and abs(r[4])<.05)
    retreat=1.-pivot[1]
    assert .3<retreat<=.85,('bounded retreat before pivot',retreat)
    assert min(r[4] for r in rows)>=-.24001
    assert any(m['mode']=='turn_retreat' for m in world.modes)
    metrics=dict(retreat_m=retreat,rear_visibility_stop_s=lost_latency,
                 rear_intrusion_stop_s=blocked_latency,arrival_s=time.monotonic()-started)
    metrics['observed_floor']=observed_floor
    (log_dir/'local_trap.json').write_text(json.dumps(metrics,indent=2)+'\n')
    print('PASS narrow trap: measured retreat, pivot, original goal; '+json.dumps(metrics),flush=True)


def check_multistage_turn(world, log_dir):
    """No rear observations: leave a short narrow throat before turning back."""
    world.wait(.35)
    world.x=world.y=world.yaw=0.
    world.points=np.array([(x,y) for x in np.arange(-.30,.351,.02) for y in (-.26,.26)])
    world.publish_map();world.wait(.5)
    first=len(world.history);started=time.monotonic()
    result=world.follow(target=-.8)
    world.until(result.done,32.)
    assert result.result().status==4, ('multistage arrival',world.x,world.y,world.yaw)
    rows=world.history[first:]
    assert any(m['mode']=='turn_sequence' for m in world.modes), 'Fixture must exercise staged recovery'
    assert min(r[4] for r in rows)>=-1.e-6, 'Never reverse into unobserved space'
    pivot=next(i for i,r in enumerate(rows) if abs(r[5])>.3 and abs(r[4])<.05)
    forward=[r for r in rows[:pivot] if r[4]>.15]
    assert forward and max(r[1] for r in rows)<.90
    walking=[r for r in rows[:pivot] if forward[0][0]+.3<r[0]<forward[-1][0]-.1]
    pauses=sum(abs(r[4])<.05 for r in walking)
    assert pauses==0, ('Unnecessary stops between committed walking stages',pauses)
    metrics=dict(arrival_s=time.monotonic()-started,forward_excursion_m=max(r[1] for r in rows),
                 walking_stage_zero_samples=pauses)
    (log_dir/'multistage_turn.json').write_text(json.dumps(metrics,indent=2)+'\n')
    print('PASS bounded multistage turn: '+json.dumps(metrics),flush=True)


def check_corridor_fluency(world, log_dir):
    metrics = []
    for width in (.70, .60, .50):
        world.corridor(width, yaw=.05)
        world.y = .02
        # Millimetre-scale uneven walls and non-centred entry; collision
        # assertions use these actual walls independently of the costmap.
        world.points[:, 1] += .005*np.sin(world.points[:, 0]*31.)
        world.publish_map()
        world.wait(.5)
        started = time.monotonic()
        result = world.follow()
        world.until(result.done, 25.)
        assert result.result().status == 4, ('narrow arrival', width, world.x)
        rows = [r for r in world.history if r[0] >= started and 1.0 <= r[1] <= 1.7]
        assert len(rows) >= 30, ('narrow samples', width, len(rows))
        speeds = [r[4] for r in rows]
        assert min(speeds) >= .35, ('narrow stop or excess caution', width, min(speeds))
        assert float(np.mean(speeds)) >= .38, ('half-speed passing gait',width,float(np.mean(speeds)))
        metric = dict(width_m=width, mean_mps=float(np.mean(speeds)),
                      minimum_mps=min(speeds), pauses=sum(v<.05 for v in speeds))
        metrics.append(metric)
        print('PASS uneven narrow corridor: '+json.dumps(metric), flush=True)
    (log_dir/'corridor_fluency.json').write_text(json.dumps(metrics, indent=2)+'\n')


def check_turn_continuity(world, log_dir):
    """Use production LIO tuning and a physical pure-yaw deadband."""
    metrics = {}
    world.yaw_gait_deadband = .30
    for yaw in (1.8, -1.8):
        world.corridor(8., yaw=yaw)
        world.wait(.4)
        started = time.monotonic()
        result = world.follow(target=2.4)
        world.until(lambda: world.command.linear.x >= .22, 5.)
        handover = time.monotonic()-started
        world.until(result.done, 15.)
        assert result.result().status == 4, ('turn goal', yaw, world.x, world.y)
        peak = max(abs(r[5]) for r in world.history if r[0] >= started)
        assert 1.40 < peak <= 1.55001, ('open turn peak', yaw, peak)
        metrics['left' if yaw < 0. else 'right'] = {
            'walking_after_seconds': handover, 'peak_yaw_rate': peak}
        print('PASS yaw deadband %.2f: initial %.2f rad, peak %.3f rad/s, walking after %.3f s, arrival' %
              (world.yaw_gait_deadband, yaw, peak, handover), flush=True)
    world.yaw_gait_deadband = 0.
    world.corridor(8.,yaw=-.90)
    world.unexecuted_yaw_direction=1.
    world.wait(.4)
    started=time.monotonic();result=world.follow(target=2.4)
    next_replan=started+.2
    while math.hypot(world.x,world.y)<=.08 and world.yaw>=-1.02 and time.monotonic()-started<7.:
        rclpy.spin_once(world,timeout_sec=.01)
        if time.monotonic()>=next_replan:
            result=world.follow(target=2.4);next_replan=time.monotonic()+.2
    recovery=time.monotonic()-started
    assert math.hypot(world.x,world.y)>.08 or world.yaw<-1.02, (
        'Unexecuted yaw did not select a checked alternative',world.x,world.y,world.yaw)
    world.until(result.done,30.)
    assert result.result().status==4,('Unexecuted yaw recovery goal',world.x,world.y,world.yaw)
    metrics['unexecuted_turn']={'alternative_progress_after_seconds':recovery,
                               'manual_intervention':False}
    world.unexecuted_yaw_direction=0.
    print('PASS unexecuted turn: checked recovery after %.3f s despite 5 Hz replans, no joystick' %
          recovery,flush=True)
    world.corridor(8., yaw=.15)
    # Alternating observed posts beside a smooth S route. The body's collision
    # assertion in World.step is independent of both controller and costmap.
    world.points = np.array([(x+dx, y+dy)
                             for x, y in ((1.0, -.35), (2.0, .35), (3.0, -.35))
                             for dx, dy in ((-.06, 0.), (0., -.06), (.06, 0.), (0., .06))])
    world.publish_map()
    world.wait(.5)
    started = time.monotonic()
    result = world.follow(target=3.6, jitter=.18, waves=2.)
    next_replan = started+.2
    replans = 0
    while not result.done() and time.monotonic()-started < 30.:
        rclpy.spin_once(world, timeout_sec=.01)
        if time.monotonic() >= next_replan:
            replans += 1
            result = world.follow(target=3.6, jitter=.18+(.01 if replans % 2 else -.01), waves=2.)
            next_replan = time.monotonic()+.2
    assert result.done() and result.result().status == 4, ('S route', world.x, world.y)
    rows = [r for r in world.history if r[0] >= started and .6 <= r[1] <= 2.8]
    assert rows
    pauses = []
    stopped_at = None
    for row in rows:
        if row[4] < .05:
            if stopped_at is None: stopped_at = row[0]
        elif stopped_at is not None:
            pauses.append(row[0]-stopped_at)
            stopped_at = None
    if stopped_at is not None: pauses.append(rows[-1][0]-stopped_at)
    metrics['s_route'] = {
        'replans': replans, 'mean_forward_mps': float(np.mean([r[4] for r in rows])),
        'pause_count': len(pauses), 'longest_pause_seconds': max(pauses, default=0.),
    }
    (log_dir/'turn_continuity.json').write_text(json.dumps(metrics, indent=2)+'\n')
    assert max(pauses, default=0.) < .20, ('repeated pauses on S route', metrics)
    print('PASS S route with observed staggered posts: '+json.dumps(metrics['s_route']), flush=True)


def main():
    root = Path(__file__).resolve().parents[4]
    nav_share = Path(get_package_share_directory('go2_navigation'))
    from go2_navigation.terrain_profiles import apply_lio_speed_limits, lio_dwb_tuning
    config = yaml.safe_load((nav_share / 'config/nav2_params.yaml').read_text())
    apply_lio_speed_limits(config)
    config['controller_server']['ros__parameters']['controller_plugins'] = ['FollowPath']
    local = config['local_costmap']['local_costmap']['ros__parameters']
    point_planning = all(x == 0. and y == 0. for x, y in yaml.safe_load(local['footprint']))
    local.update(global_frame='odom_lio', plugins=['test_layer', 'inflation_layer'])
    local['test_layer'] = {'plugin': 'nav2_costmap_2d::StaticLayer',
                           'map_topic': '/test/fluency_map', 'map_subscribe_transient_local': True,
                           'subscribe_to_updates': False, 'track_unknown_space': False}
    config['controller_server']['ros__parameters']['FollowPath'].update(lio_dwb_tuning())
    config['controller_server']['ros__parameters']['FollowPath']['debug_trajectory_details'] = True
    config['controller_server']['ros__parameters']['failure_tolerance'] = 2.5
    front, rear, width = configured_protection()
    config['controller_server']['ros__parameters']['FollowPath'].update({
        'execution_safety.enabled': True,
        'execution_safety.unitree_constraints_required': '--unitree-pole' in sys.argv,
        'execution_safety.memory_required': '--no-memory' not in sys.argv,
        'execution_safety.body_front': front,
        'execution_safety.body_rear': rear,
        'execution_safety.body_half_width': width,
        'corridor_alignment': True,
        # Keep the 72 cm cruise case outside the alignment classifier while
        # exercising the narrower, physically impassable corridor below.
        'corridor_max_width': .55,
    })
    if any(flag in sys.argv for flag in ('--unitree-pole','--field-walk','--turn-continuity','--corridor-fluency','--local-trap','--smooth-caution','--observed-rear','--multistage-turn')):
        config['controller_server']['ros__parameters']['FollowPath'].update(
            corridor_max_width=.70, debug_trajectory_details=False)
    log_dir = root / 'reports' / ('navigation_fluency_' + time.strftime('%Y%m%d_%H%M%S'))
    log_dir.mkdir(parents=True, exist_ok=False)
    children, logs = [], []
    rclpy.init()
    world = World()
    world.corridor(.72)
    try:
        with tempfile.TemporaryDirectory(prefix='go2_fluency_') as work:
            params = Path(work) / 'nav2.yaml'
            params.write_text(yaml.safe_dump(config))
            collision = root / 'ros2_ws/src/go2_lio_navigation/config/collision_monitor.yaml'
            gate_memory = 'true' if '--field-walk' in sys.argv else 'false'
            commands = [
                ('controller', ['/opt/ros/humble/lib/nav2_controller/controller_server',
                                '--ros-args', '--params-file', str(params), '-r', 'cmd_vel:=/cmd_vel_nav']),
                ('smoother', ['/opt/ros/humble/lib/nav2_velocity_smoother/velocity_smoother',
                              '--ros-args', '--params-file', str(params), '-r', 'cmd_vel:=/cmd_vel_nav',
                              '-r', 'cmd_vel_smoothed:=/cmd_vel']),
                ('collision', ['/opt/ros/humble/lib/nav2_collision_monitor/collision_monitor',
                               '--ros-args', '--params-file', str(collision)]),
                ('gate', ['/usr/bin/python3', str(root / 'ros2_ws/src/go2_lio_navigation/scripts/scan_safety_gate.py'),
                          '--ros-args', '-p', 'memory_required:=' + gate_memory]),
            ]
            if world.unitree:
                commands[-1][1].extend(['-p', 'lidar_source:=unitree'])
                if '--field-walk' in sys.argv:
                    commands[-1][1].extend(['-p', 'unitree_near_monitor_only:=true'])
            for label, command in commands:
                log = (log_dir / (label + '.log')).open('w')
                logs.append(log)
                children.append(subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                                 start_new_session=True))
            for name in ('/controller_server', '/velocity_smoother', '/collision_monitor'):
                world.lifecycle(name, Transition.TRANSITION_CONFIGURE)
                world.lifecycle(name, Transition.TRANSITION_ACTIVATE)
            world.until(world.action.server_is_ready)
            world.wait(.5)
            if world.unitree:
                check_unitree_pole(world, log_dir)
                return
            if '--crossing-steering' in sys.argv:
                check_crossing_steering(world)
                return
            if '--multistage-turn' in sys.argv:
                check_multistage_turn(world,log_dir)
                return
            if '--observed-rear' in sys.argv:
                check_local_trap(world,log_dir,observed_floor=True)
                return
            if '--smooth-caution' in sys.argv:
                check_smooth_caution(world,log_dir)
                return
            if '--local-trap' in sys.argv:
                check_local_trap(world, log_dir)
                return
            if '--turn-continuity' in sys.argv:
                check_turn_continuity(world, log_dir)
                return
            if '--corridor-fluency' in sys.argv:
                check_corridor_fluency(world, log_dir)
                return
            start = time.monotonic()
            result = world.follow()
            next_replan = time.monotonic() + .5
            replans = 0
            while not result.done() and time.monotonic() - start < 25.:
                rclpy.spin_once(world, timeout_sec=.01)
                if time.monotonic() >= next_replan:
                    result = world.follow()
                    replans += 1
                    next_replan = time.monotonic() + .5
            assert result.done() and result.result().status == 4, ('corridor goal', world.x, world.y, world.yaw)
            rows = [r for r in world.history if r[0] >= start and 1.0 <= r[1] <= 1.8]
            assert len(rows) >= 40, ('insufficient corridor samples', len(rows))
            assert all(r[4] >= .20 for r in rows), ('creep/stop in static corridor', min(r[4] for r in rows))
            if not point_planning:
                assert any(m['mode'] == 'corridor_align' for m in world.modes), world.modes
                assert any(m['mode'] == 'corridor_track' for m in world.modes), world.modes
            body = world.body_footprint
            assert body and body.header.frame_id == 'base_link'
            assert abs(max(p.x for p in body.polygon.points) - world.front) < 1.e-6
            assert abs(min(p.x for p in body.polygon.points) + world.rear) < 1.e-6
            assert abs(max(p.y for p in body.polygon.points) - world.half_width) < 1.e-6
            assert world.trajectory_diagnostics, 'Critic diagnostics not published'
            print('PASS 72 cm corridor: %d replans, no cruise stop/creep, %.2f s' %
                  (replans, time.monotonic() - start), flush=True)
            world.corridor(8., yaw=0.)
            world.wait(.4)
            open_start = time.monotonic()
            result = world.follow(target=3.6)
            next_open_replan = open_start+.2
            open_replans = 0
            while not result.done() and time.monotonic()-open_start < 15.:
                rclpy.spin_once(world, timeout_sec=.01)
                if time.monotonic() >= next_open_replan:
                    open_replans += 1
                    result = world.follow(target=3.6, jitter=.04 if open_replans % 2 else -.04)
                    next_open_replan = time.monotonic()+.2
            assert result.done() and result.result().status == 4, ('open goal', world.x, world.y)
            open_rows = [r for r in world.history if r[0] >= open_start and .8 <= r[1] <= 2.5]
            assert len(open_rows) >= 40
            assert all(r[4] >= .20 for r in open_rows), ('open cruise stop', min(r[4] for r in open_rows))
            open_mean = float(np.mean([r[4] for r in open_rows]))
            peak = max(r[4] for r in open_rows)
            assert .80 < peak <= .90001, ('open cruise peak', peak)
            assert open_mean >= .75, ('unnecessary open-space slowdown', open_mean)
            print('PASS open straight cruise: %d replans at 5 Hz, mean %.3f m/s, peak %.3f m/s, no stop/creep' %
                  (open_replans, open_mean, peak), flush=True)

            # User clearance is measured from the body EDGE, not its centre.
            world.corridor(2.*(world.half_width+.50),yaw=0.)
            world.wait(.4)
            edge_start=time.monotonic()
            result=world.follow(target=3.6)
            world.until(lambda:result.done(),18.)
            assert result.result().status==4,('50 cm body-edge goal',world.x,world.y)
            edge_rows=[r for r in world.history if r[0]>=edge_start and .8<=r[1]<=2.5]
            assert len(edge_rows)>=40
            edge_mean=float(np.mean([r[4] for r in edge_rows]))
            assert min(r[4] for r in edge_rows)>=.22,('body-edge cruise paused',edge_rows)
            assert edge_mean>=.55,('body-edge cruise too slow',edge_mean)
            print('PASS 50 cm body-edge clearance on both sides: mean %.3f m/s, no pause' %
                  edge_mean,flush=True)

            if point_planning:
                world.corridor(1.0, yaw=1.80)
                world.publish_map(block_robot=True)
                world.wait(.4)
                result = world.follow(target=2.30)
                world.wait(1.40)
                assert not result.done() and abs(world.yaw - 1.80) < .01
                first_mode = len(world.modes)
                world.publish_map()
                # Commands and throttled diagnostics arrive on independent
                # subscriptions. Wait for both instead of assuming ordering.
                world.until(lambda: world.command.angular.z < -.14 and any(
                    m['mode'] == 'path_align' and m['command'][1] < 0.
                    for m in world.modes[first_mode:]), 2.)
                assert any(m['mode'] == 'path_align' and m['command'][1] < 0.
                           for m in world.modes[first_mode:]), world.modes[first_mode:]
                world.until(result.done, 20.)
                assert result.result().status == 4
                print('PASS preferred turn starts after a temporarily blocked alignment', flush=True)

                # Both rear corners block a pivot at the starting pose. The front is
                # open, and a short walk creates room to align with the same route.
                world.corridor(1.0, yaw=1.45)
                c, s = math.cos(world.yaw), math.sin(world.yaw)
                rear_x = -world.rear + .035
                rear_y = world.half_width + .025
                world.points = np.array([(c * rear_x - s * y, s * rear_x + c * y)
                                         for y in (-rear_y, rear_y)])
                world.publish_map()
                world.wait(.4)
                first_mode = len(world.modes)
                first_sample = len(world.history)
                result = world.follow(target=2.25)
                world.until(lambda: any(m['mode'] == 'turn_reposition'
                                        for m in world.modes[first_mode:]), 3.)
                world.until(result.done, 20.)
                assert result.result().status == 4, ('tight turn', world.x, world.y, world.yaw)
                following = world.history[first_sample:]
                first_pivot = next(row for row in following if abs(row[5]) > .14 and row[4] < .06)
                assert .025 <= math.hypot(*first_pivot[1:3]) <= .31, first_pivot
                print('PASS tight turn: guarded forward reposition, pivot and arrival', flush=True)

            if point_planning:
                for width in (1.0, .60, .50):
                    world.corridor(width, yaw=0.)
                    world.wait(.5)
                    result = world.follow()
                    world.until(result.done, 20.)
                    assert result.result().status == 4, ('point corridor', width, world.x)
                    print('PASS point planning through %.0f cm corridor%s' %
                          (100. * width, ' inside the 30 cm soft band' if width < .60 else ''), flush=True)

            # A new goal resets state. Scan-loss protection must still close
            # even when the cached obstacle geometry is unchanged.
            world.corridor(.72, yaw=0.)
            world.wait(.4)
            result = world.follow(target=2.4)
            world.until(lambda: world.command.linear.x > .22)
            world.scan_enabled = False
            lost = time.monotonic()
            world.until(lambda: world.command.linear.x == 0., .45)
            world.until(lambda: world.gate_diagnostics[-1]['stop_reason'] == 'scan_unavailable', .2)
            assert time.monotonic() - lost < .5
            world.scan_enabled = True
            world.until(lambda: world.command.linear.x > .22)
            world.scan_extra = [(world.front - .01, 0.)]
            danger = time.monotonic()
            world.until(lambda: world.command.linear.x == 0., .20)
            reaction = time.monotonic() - danger
            world.wait(2.8)
            assert not result.done(), 'A transient protected-body hold must retain the path'
            assert world.command.linear.x==0. and world.command.angular.z==0.
            world.scan_extra = []
            world.until(lambda: world.command.linear.x > .22)
            world.until(result.done, 20.)
            assert result.result().status == 4
            print('PASS cached geometry: scan loss stops, fresh scan recovers and reaches goal', flush=True)
            print('PASS one new return inside protected footprint stops in %.3f s' % reaction, flush=True)
            print('PASS 2.8 s body-obstacle hold keeps the goal and resumes after clearance',flush=True)

            blocked_width = 2. * world.half_width - .04
            world.corridor(blocked_width, yaw=0.)
            world.wait(.5)
            result = world.follow(target=.20)
            world.until(result.done, 5.)
            assert result.result().status == 4, 'A blocked door beyond a nearby goal must not reject arrival'
            print('PASS short goal before an impassable door still succeeds', flush=True)
            result = world.follow()
            world.until(result.done, 12.)
            assert result.result().status == 6, result.result()
            assert world.x < .8 - world.front + .04, ('entered physically impassable corridor', world.x)
            print('PASS %.0f cm corridor: cannot enter with %.0f cm protected width' %
                  (100. * blocked_width, 200. * world.half_width), flush=True)
            report = {'point_planning': point_planning,
                      'physical_rectangle': [world.front, world.rear, world.half_width],
                      'replans': replans, 'corridor_min_cruise_speed': min(r[4] for r in rows),
                      'body_edge_50cm_mean_cruise_speed':edge_mean,
                      'controller_modes': sorted({m['mode'] for m in world.modes}),
                      'gate': world.gate_diagnostics[-1], 'logs': str(log_dir)}
            (log_dir / 'result.json').write_text(json.dumps(report, indent=2) + '\n')
    finally:
        (log_dir / 'trace.json').write_text(json.dumps({
            'commands': world.history, 'modes': world.modes,
            'gate': world.gate_diagnostics, 'trajectories': world.trajectory_diagnostics}) + '\n')
        for p in reversed(children):
            if p.poll() is None:
                os.killpg(p.pid, signal.SIGINT)
        bad_exits = []
        for p in children:
            try:
                p.wait(timeout=7.)
            except subprocess.TimeoutExpired:
                os.killpg(p.pid, signal.SIGKILL)
                p.wait(timeout=3.)
            if p.returncode not in (0, -signal.SIGINT):
                bad_exits.append(p.returncode)
        for log in logs:
            log.close()
        world.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
        print('Logs: ' + str(log_dir), flush=True)
        if bad_exits:
            raise AssertionError(('Native child shutdown failed', bad_exits))


if __name__ == '__main__':
    main()
