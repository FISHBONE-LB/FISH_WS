#!/usr/bin/python3
"""Publish the navigation front-end streams from factory Unitree LiDAR and odometry."""

from collections import OrderedDict, deque
from concurrent.futures import ThreadPoolExecutor
import json
import math
import signal
import time

import numpy as np
import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.executors import ExternalShutdownException
from rclpy.clock import Clock, ClockType
from rclpy.node import Node
from rclpy.signals import SignalHandlerOptions
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import PointCloud2, PointField
from sensor_msgs_py.point_cloud2 import create_cloud
from std_msgs.msg import Bool, Header, String
from unitree_go.msg import SportModeState

from .unitree_cloud import (ROTATION, TRANSLATION, decode_cloud, factory_transform_error,
                            l1_housing_returns)


NANOSECONDS = 1_000_000_000
SENSOR_FRAME = 'unitree_lidar_aligned'
CLOUD_FIELDS = [
    PointField(name=name, offset=4 * index, datatype=PointField.FLOAT32, count=1)
    for index, name in enumerate(('x', 'y', 'z', 'intensity'))
]


def source_stamp(message):
    stamp = message.header.stamp
    return stamp.sec * NANOSECONDS + stamp.nanosec


def rotate(quaternions, vectors):
    xyz = quaternions[..., :3]
    uv = 2.0 * np.cross(xyz, vectors)
    return vectors + quaternions[..., 3:] * uv + np.cross(xyz, uv)


def yaw_of(rotation):
    x, y, z, w = rotation
    return math.atan2(2 * (w*z + x*y), 1 - 2 * (y*y + z*z))


class StationaryRegistration:
    """Constrain reference XY and yaw only during independently confirmed stops."""

    def __init__(self):
        self.settled_since = None
        self.anchor = None
        self.history = deque()
        self.yaw_offset = 0.
        self.xy_offset = np.zeros(2)

    @staticmethod
    def turn_xy(xy, angle):
        c, s = math.cos(angle), math.sin(angle)
        x, y = xy
        return np.array([c*x - s*y, s*x + c*y])

    def update(self, stamp, position, orientation, confirmed_still):
        yaw = yaw_of(orientation)
        if self.history:
            previous_stamp, previous_xy, previous_yaw = self.history[-1]
            gap = (stamp - previous_stamp) / NANOSECONDS
            # Keep discontinuities visible to the scan deskew validator.
            if (not 0. < gap <= .05 or np.linalg.norm(position[:2] - previous_xy) > .012 or
                    abs(math.remainder(yaw - previous_yaw, math.tau)) > .025):
                self.history.clear()
                confirmed_still = False
        while self.history and stamp - self.history[0][0] > 250_000_000:
            self.history.popleft()
        if self.history:
            _, past_xy, past_yaw = self.history[0]
            if (np.linalg.norm(position[:2] - past_xy) > .025 or
                    abs(math.remainder(yaw - past_yaw, math.tau)) > .055):
                confirmed_still = False
        self.history.append((stamp, position[:2], yaw))

        corrected_xy = self.turn_xy(position[:2], self.yaw_offset) + self.xy_offset
        if not confirmed_still:
            self.settled_since = self.anchor = None
        else:
            if self.settled_since is None:
                self.settled_since = stamp
            if self.anchor is None and stamp - self.settled_since >= 450_000_000:
                self.anchor = (corrected_xy, yaw + self.yaw_offset)
            if self.anchor is not None:
                corrected_xy, anchored_yaw = self.anchor
                self.yaw_offset = math.remainder(anchored_yaw - yaw, math.tau)
                self.xy_offset = corrected_xy - self.turn_xy(position[:2], self.yaw_offset)

        # Preserve current roll, pitch and height. Keeping the last alignment
        # on release lets movement resume in the same odometry frame.
        c, s = math.cos(self.yaw_offset / 2), math.sin(self.yaw_offset / 2)
        x, y, z, w = orientation
        return (np.r_[corrected_xy, position[2]],
                np.array([c*x - s*y, s*x + c*y, c*z + s*w, c*w - s*z]))


def interpolate_poses(stamps, positions, orientations, query):
    """Interpolate only with continuous, bracketing native odometry."""
    after = np.clip(np.searchsorted(stamps, query), 1, len(stamps) - 1)
    before = after - 1
    gap = stamps[after] - stamps[before]
    if np.any(gap > 50_000_000):
        raise ValueError('native odometry gap across scan')
    fraction = ((query - stamps[before]) / gap)[:, None]
    nearest = orientations[before]
    following = orientations[after]
    following = np.where(np.sum(nearest * following, axis=1, keepdims=True) < 0,
                         -following, following)
    angle = np.abs(np.sum(nearest * following, axis=1))
    travel = np.linalg.norm(positions[after] - positions[before], axis=1)
    if np.any(travel > .025 + 1.8 * gap / NANOSECONDS) or np.any(angle < .997):
        raise ValueError('native odometry jumped during scan')
    position = positions[before] + fraction * (positions[after] - positions[before])
    rotation = nearest + fraction * (following - nearest)
    rotation /= np.linalg.norm(rotation, axis=1, keepdims=True)
    return position, rotation


def scan_geometry(raw, body):
    """Keep factory returns plus validated front and rear observations.

    Factory body filtering removes much of the rear low-height surface. Keep
    actual rear endpoints outside the chassis for the downstream measured
    ground/obstacle classifier; never manufacture free rays from missing data.
    """
    raw_points, raw_keys = raw
    body_points, body_keys = body
    if factory_transform_error(raw, body) > .005:
        raise ValueError('native lidar-to-body transform failed validation')
    raw_body = raw_points @ ROTATION.T + TRANSLATION
    near = (np.isfinite(raw_body).all(axis=1) &
            (raw_body[:, 0] >= .40) & (raw_body[:, 0] <= .85) &
            (np.abs(raw_body[:, 1]) <= .85) &
            (raw_body[:, 2] >= -.18) & (raw_body[:, 2] <= .80))
    rear = (np.isfinite(raw_body).all(axis=1) & (raw_body[:, 0] < -.45) &
            (np.linalg.norm(raw_body[:, :2], axis=1) <= 3.) &
            (raw_body[:, 2] >= -1.5) & (raw_body[:, 2] <= .5))
    close_points, close_keys = raw_body[near | rear], raw_keys[near | rear]
    extra = ~np.isin(close_keys, body_keys)
    good = np.isfinite(body_points).all(axis=1) & (
        np.linalg.norm(body_points - TRANSLATION, axis=1) > .01)
    points = np.concatenate((body_points[good], close_points[extra]))
    keys = np.concatenate((body_keys[good], close_keys[extra]))
    # Factory body filtering and raw supplements must share the same small
    # physical housing exclusion. Do this before motion compensation, while
    # points still have their acquisition-relative coordinates. Keep raw
    # clearing segments untouched: housing hits still act as occluders there.
    raw_from_body=(points-TRANSLATION)@ROTATION
    keep=~l1_housing_returns(raw_from_body)
    points,keys=points[keep],keys[keep]
    return points, point_offsets(keys, minimum_points=32)


def point_offsets(keys, minimum_points=0):
    seconds = keys.astype(np.uint32).view(np.float32)
    if len(keys) < minimum_points or not np.all(np.isfinite(seconds) & (seconds >= 0) & (seconds <= .15)):
        raise ValueError('invalid native point times or insufficient lidar returns')
    return np.rint(seconds.astype(float) * NANOSECONDS).astype(np.int64)


def near_clearance_rays(raw, stamp, start, end, odom, sensor_position, end_rotation,
                        with_origins=False):
    """Deskew actual endpoints and, optionally, their acquisition origins.

    Legacy XYZ consumers require a stationary origin. Six-field consumers
    check each measured segment independently, including during locomotion.
    """
    # The legacy single-origin format cannot represent walking. Reject it
    # early; the production six-field format retains the measured origins.
    positions, rotations = interpolate_poses(*odom, np.array([start, end]))
    origins = positions + rotate(rotations, TRANSLATION)
    if not with_origins and np.any(np.linalg.norm(origins-sensor_position, axis=1) > .005):
        return None
    points, keys = raw
    aligned = points @ ROTATION.T
    horizontal_range = np.linalg.norm(aligned[:, :2], axis=1)
    valid = np.isfinite(aligned).all(axis=1) & (horizontal_range > .01) & (horizontal_range <= 5.5)
    query = stamp + point_offsets(keys[valid])
    covered = (query >= start) & (query <= end)
    if not np.any(covered):
        return None
    xyz = aligned[valid][covered]
    positions, rotations = interpolate_poses(*odom, query[covered])
    origins = positions + rotate(rotations, TRANSLATION)
    # Keep the legacy contract even when the origin excursion occurs only
    # inside the scan rather than at its start/end poses.
    if not with_origins and np.any(np.linalg.norm(origins - sensor_position, axis=1) > .005):
        return None
    inverse = end_rotation * [-1, -1, -1, 1]
    endpoints = rotate(inverse, rotate(rotations, xyz) + origins - sensor_position)
    if with_origins:
        return np.column_stack((endpoints, rotate(inverse, origins-sensor_position)))
    return endpoints


class ScanPending(Exception):
    def __init__(self, geometry):
        self.geometry = geometry


def prepare_native_scan(stamp, pair, poses, planar, with_clearance=True):
    """CPU work on an immutable snapshot; never reads clocks or publishes ROS."""
    raw = pair.get('raw_geometry')
    if 'geometry' not in pair:
        raw = decode_cloud(pair['raw'])
        points, offsets = scan_geometry(raw, decode_cloud(pair['body']))
        query = stamp + offsets
        geometry = (points, query, int(query.min()), int(query.max()))
    else:
        geometry = pair['geometry']
    points, query, start, end = geometry
    if end > poses[-1][0]:
        raise ScanPending((raw, geometry))
    if start < poses[0][0]:
        raise ValueError('native odometry does not cover scan start')
    odom = tuple(map(np.asarray, zip(*poses)))
    positions, rotations = interpolate_poses(*odom, query)
    rays = None
    if not planar and with_clearance:
        end_index = int(query.argmax())
        end_rotation = rotations[end_index]
        sensor_position = rotate(end_rotation, TRANSLATION) + positions[end_index]
        try:
            rays = near_clearance_rays(raw, stamp, start, end, odom, sensor_position,
                                       end_rotation, with_origins=True)
        except ValueError:
            pass  # Optional clearance must not invalidate a validated navigation scan.
    return end, query, points, positions, rotations, rays


def prepare_reference_rays(stamp, pair, poses, result):
    end, query, _, positions, rotations, _ = result
    index=int(query.argmax())
    raw=pair.get('raw_geometry')
    if raw is None:raw=decode_cloud(pair['raw'])
    return near_clearance_rays(raw,stamp,int(query.min()),end,
        tuple(map(np.asarray,zip(*poses))),
        rotate(rotations[index],TRANSLATION)+positions[index],rotations[index],with_origins=True)


class UnitreeNavigationSource(Node):
    def __init__(self):
        super().__init__('unitree_navigation_source')
        self.poses = deque(maxlen=200)
        self.scans = OrderedDict()
        self.last_scan = 0
        self.origin = None
        self.clock_offset = None
        self.clock_offsets = deque(maxlen=200)
        self.clock_started = time.monotonic_ns()
        self.last_clock_update = self.clock_started
        self.clock_fault = ''
        self.epoch_errors = 0
        self.last_output = -math.inf
        self.output_stamp = None
        self.good_frames = 0
        self.published_frames = 0
        self.rejected_frames = 0
        self.last_rejection = ''
        self.last_valid = None
        self.scan_worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix='native-deskew')
        self.pending_scan = None
        self.clearance_worker=ThreadPoolExecutor(max_workers=1,thread_name_prefix='reference-rays')
        self.pending_clearance=None
        self.last_clearance_start=-math.inf
        self.processing_ms = 0.
        self.world_frame = self.declare_parameter('world_frame', 'odom_lio').value
        self.planar_frame = self.declare_parameter('planar_frame', '').value
        self.registration = StationaryRegistration()
        self.body_report_stamp = None
        self.body_still = False
        self.last_nonzero_command = None
        qos = QoSProfile(depth=2)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.valid_pub = self.create_publisher(Bool, '/unitree/navigation_source/valid', latched)
        self.status_pub = self.create_publisher(String, '/unitree/navigation_source/status', latched)
        if self.planar_frame:
            self.planar_pub = self.create_publisher(PointCloud2, '/unitree/navigation_cloud_planar', qos)
        else:
            self.pose_pub = self.create_publisher(Odometry, '/Odometry', qos)
            self.world_pub = self.create_publisher(PointCloud2, '/cloud_registered', qos)
            self.sensor_pub = self.create_publisher(PointCloud2, '/cloud_registered_body', qos)
            # New topic prevents an older XYZ-only consumer from silently
            # interpreting moving-origin segments as single-origin rays.
            self.rays_pub = self.create_publisher(PointCloud2, '/unitree/near_clearance_segments', qos)
            motion_qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
            self.create_subscription(SportModeState, '/lf/sportmodestate', self.on_body_motion, motion_qos)
            self.create_subscription(Twist, '/cmd_vel_guarded', self.on_command, motion_qos)
        odom_qos = QoSProfile(depth=64, reliability=ReliabilityPolicy.BEST_EFFORT)
        cloud_qos = QoSProfile(depth=2, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.create_subscription(Odometry, '/utlidar/robot_odom', self.on_pose, odom_qos)
        self.create_subscription(PointCloud2, '/utlidar/cloud',
                                 lambda msg: self.on_cloud(msg, 'raw'), cloud_qos)
        self.create_subscription(PointCloud2, '/utlidar/cloud_base',
                                 lambda msg: self.on_cloud(msg, 'body'), cloud_qos)
        self.steady_clock = Clock(clock_type=ClockType.STEADY_TIME)
        self.create_timer(.05, self.publish_health, clock=self.steady_clock)
        self.create_timer(.5, self.publish_status, clock=self.steady_clock)
        self.create_timer(.01, self.publish_scan, clock=self.steady_clock)
        self.publish_health()

    def on_body_motion(self, message):
        vx, vy = message.velocity[:2]
        wz = message.yaw_speed
        gyro = message.imu_state.gyroscope
        self.body_report_stamp = time.monotonic_ns()
        self.body_still = (all(math.isfinite(v) for v in (vx, vy, wz, *gyro)) and
                           math.hypot(vx, vy) < .018 and abs(wz) < .025 and
                           math.hypot(*gyro) < .045)

    def on_command(self, message):
        if (math.hypot(message.linear.x, message.linear.y) > .01 or
                abs(message.angular.z) > .025):
            self.last_nonzero_command = time.monotonic_ns()

    def on_pose(self, message):
        if self.clock_fault:
            return
        stamp = source_stamp(message)
        if (message.header.frame_id != 'odom' or message.child_frame_id != 'base_link' or stamp <= 0):
            self.get_logger().warning('Unexpected native odometry frame or stamp', throttle_duration_sec=2)
            return
        if self.poses and stamp <= self.poses[-1][0]:
            if stamp < self.poses[-1][0] - 100_000_000:
                self.observe_epoch_error('native odometry time moved backwards')
            return
        pose = message.pose.pose
        p, q = pose.position, pose.orientation
        position = np.array([p.x, p.y, p.z])
        orientation = np.array([q.x, q.y, q.z, q.w])
        norm = np.linalg.norm(orientation)
        if not np.isfinite(position).all() or not .98 < norm < 1.02:
            return
        steady_now = time.monotonic_ns()
        arrival_offset = steady_now - stamp
        if self.clock_offset is None:
            self.clock_offsets.append(arrival_offset)
            if len(self.clock_offsets) >= 50 and steady_now - self.clock_started >= 800_000_000:
                earliest = min(self.clock_offsets)
                if max(self.clock_offsets) - earliest <= 80_000_000:
                    # Align device time to a monotonic clock so host wall-clock
                    # steps are distinct from native resets and queue delays.
                    self.clock_offset = earliest - 20_000_000
                    self.last_clock_update = steady_now
                    self.clock_offsets.clear()
                    self.origin = position.copy()
                    self.get_logger().info('Native odometry clock mapping established')
        else:
            estimated_age = arrival_offset - self.clock_offset
            if estimated_age < -250_000_000:
                self.observe_epoch_error('native odometry time advanced discontinuously')
                return
            self.epoch_errors = 0
            if estimated_age > 175_000_000:
                return  # A delayed packet is not a clock reset.
            self.clock_offsets.append(arrival_offset)
            interval = steady_now - self.last_clock_update
            if interval >= NANOSECONDS:
                estimate = min(self.clock_offsets) - 20_000_000
                # Follow oscillator drift at at most 0.5 ms per second.
                # Queued packets cannot instantly move the time mapping.
                limit = min(interval, 2 * NANOSECONDS) // 2000
                correction = max(-limit, min(limit, estimate - self.clock_offset))
                self.clock_offset += correction
                self.last_clock_update = steady_now
                self.clock_offsets.clear()
        orientation /= norm
        if not self.planar_frame:
            stationary = (self.body_still and self.body_report_stamp is not None and
                          steady_now - self.body_report_stamp <= 200_000_000 and
                          (self.last_nonzero_command is None or
                           steady_now - self.last_nonzero_command > 400_000_000))
            position, orientation = self.registration.update(stamp, position, orientation, stationary)
        self.poses.append((stamp, position, orientation))
        self.publish_scan()

    def observe_epoch_error(self, reason):
        self.epoch_errors += 1
        if self.epoch_errors < 3:
            return
        self.clock_fault = reason
        self.scans.clear()
        self.publish_health()
        self.publish_status()
        self.get_logger().error(f'{reason}. Restart the Unitree navigation session.')

    def scan_age(self):
        if self.output_stamp is None:
            return None
        return (self.get_clock().now().nanoseconds - self.output_stamp) / NANOSECONDS

    def publish_health(self):
        age = self.scan_age()
        fresh = (not self.clock_fault and age is not None and -.05 <= age <= .25 and
                 time.monotonic() - self.last_output <= .25)
        if not fresh:
            self.good_frames = 0
        valid = fresh and self.good_frames >= 3
        if valid != self.last_valid:
            self.valid_pub.publish(Bool(data=bool(valid)))
            self.last_valid = valid

    def publish_status(self):
        age = self.scan_age()
        self.status_pub.publish(String(data=json.dumps({
            'valid': self.last_valid,
            'clock_ready': self.clock_offset is not None,
            'fault': self.clock_fault,
            'estimated_scan_age_ms': round(age * 1000, 1) if age is not None else None,
            'published_frames': self.published_frames,
            'rejected_frames': self.rejected_frames,
            'last_rejection': self.last_rejection,
            'processing_ms': round(self.processing_ms, 1),
            'processing_pending': self.pending_scan is not None,
            'clearance_ray_model': 'per_point_origin_v1',
            'self_filter': 'l1_documented_housing_v1',
            'stationary_registration': self.registration.anchor is not None,
        })))

    def on_cloud(self, message, kind):
        if self.clock_fault:
            return
        stamp = source_stamp(message)
        expect_frame = 'utlidar_lidar' if kind == 'raw' else 'base_link'
        if stamp <= self.last_scan or message.header.frame_id != expect_frame:
            return
        pair = self.scans.setdefault(stamp, {})
        pair[kind] = message
        while len(self.scans) > 4:
            self.scans.popitem(last=False)
        self.publish_scan()

    def publish_scan(self):
        UnitreeNavigationSource.publish_clearance(self)
        if self.clock_fault or self.clock_offset is None or len(self.poses) < 2:
            return
        if self.pending_scan is not None:
            stamp, started, future = self.pending_scan
            if not future.done():
                return
            self.pending_scan = None
            self.processing_ms = (time.monotonic()-started)*1000.
            try:
                result = future.result()
                # Keep the actual acquisition time. A late worker result is
                # still rejected by publish_geometry's original freshness guard.
                if stamp > self.last_scan:
                    self.publish_geometry(stamp, *result)
                    # Optional reference clearing must never delay current
                    # navigation geometry, pose validation or obstacle scans.
                    if (not self.planar_frame and self.pending_clearance is None and
                            time.monotonic()-self.last_clearance_start >= .20):
                        pair,poses=self.pending_inputs
                        self.last_clearance_start=time.monotonic()
                        self.pending_clearance=(self.output_stamp,self.clearance_worker.submit(
                            prepare_reference_rays,stamp,pair,poses,result))
                for old in tuple(self.scans):
                    if old <= stamp:
                        del self.scans[old]
            except ScanPending as pending:
                if stamp in self.scans:
                    raw, geometry = pending.geometry
                    self.scans[stamp].update(raw_geometry=raw, geometry=geometry)
            except (ValueError, TypeError, BufferError) as error:
                self.rejected_frames += 1
                self.last_rejection = str(error)
                self.scans.pop(stamp, None)
                self.get_logger().warning(
                    'Unitree scan dropped: %s (worker %.1f ms)' % (error, self.processing_ms),
                    throttle_duration_sec=2)
        now = time.monotonic_ns()
        for stamp in sorted(self.scans, reverse=True):
            pair = self.scans[stamp]
            if stamp <= self.last_scan or now - stamp - self.clock_offset > 230_000_000:
                del self.scans[stamp]
                continue
            if 'raw' not in pair or 'body' not in pair:
                continue
            if 'geometry' in pair and pair['geometry'][3] > self.poses[-1][0]:
                continue
            # Exactly one job, with latest-only inputs. Native pose callbacks
            # keep running while NumPy validates and deskews the cloud.
            self.pending_inputs=(dict(pair),tuple(self.poses))
            self.pending_scan = (stamp, time.monotonic(), self.scan_worker.submit(
                prepare_native_scan, stamp, *self.pending_inputs, bool(self.planar_frame), False))
            return

    def publish_clearance(self):
        pending=getattr(self,'pending_clearance',None)
        if pending is None or not pending[1].done():return
        stamp,future=pending
        self.pending_clearance=None
        try:
            rays=future.result()
            age=(self.get_clock().now().nanoseconds-stamp)/1.e9
            if rays is None or not -.05<=age<=.30:return
            fields=[PointField(name=name,offset=4*i,datatype=PointField.FLOAT32,count=1)
                    for i,name in enumerate(('x','y','z','origin_x','origin_y','origin_z'))]
            self.rays_pub.publish(create_cloud(
                Header(stamp=Time(nanoseconds=stamp).to_msg(),frame_id=SENSOR_FRAME),
                fields,rays.astype(np.float32)))
        except (ValueError,TypeError,BufferError):
            pass  # A failed clearing job never asserts free space or stalls navigation.

    def destroy_node(self):
        self.scan_worker.shutdown(wait=True, cancel_futures=True)
        self.clearance_worker.shutdown(wait=True, cancel_futures=True)
        return super().destroy_node()

    def publish_geometry(self, stamp, end, query, points, positions, rotations, rays=None):
        end_index = int(query.argmax())
        end_position = positions[end_index] - self.origin
        end_rotation = rotations[end_index]
        world = rotate(rotations, points) + positions - self.origin
        age = time.monotonic_ns() - end - self.clock_offset
        if not -50_000_000 <= age <= 200_000_000:
            raise ValueError('native scan is outside the host freshness window')
        mapped = self.get_clock().now().nanoseconds - age
        if self.output_stamp is not None and mapped <= self.output_stamp:
            raise ValueError('ROS clock moved backwards; waiting for monotonic output')
        ros_stamp = Time(nanoseconds=mapped).to_msg()
        if self.planar_frame:
            x, y, z, w = end_rotation
            yaw = math.atan2(2 * (w*z + x*y), 1 - 2 * (y*y + z*z))
            inverse_heading = np.array([0., 0., -math.sin(yaw/2), math.cos(yaw/2)])
            planar = rotate(inverse_heading, world - end_position)
            self.planar_pub.publish(self.cloud(ros_stamp, self.planar_frame, planar))
        else:
            if rays is not None:
                fields = [PointField(name=name, offset=4*i, datatype=PointField.FLOAT32, count=1)
                          for i,name in enumerate(('x','y','z','origin_x','origin_y','origin_z'))]
                self.rays_pub.publish(create_cloud(Header(stamp=ros_stamp, frame_id=SENSOR_FRAME),
                                                  fields, rays.astype(np.float32)))
            self.publish_registered(ros_stamp, world, end_position, end_rotation)
        if time.monotonic() - self.last_output > .25:
            self.good_frames = 0
        self.last_output = time.monotonic()
        self.output_stamp = mapped
        self.good_frames += 1
        self.published_frames += 1
        self.publish_health()
        self.last_scan = stamp

    def publish_registered(self, ros_stamp, world, end_position, end_rotation):
        sensor_position = rotate(end_rotation, TRANSLATION) + end_position
        inverse_rotation = end_rotation * [-1, -1, -1, 1]
        sensor = rotate(inverse_rotation, world - sensor_position)
        odometry = Odometry(header=Header(stamp=ros_stamp, frame_id=self.world_frame),
                            child_frame_id=SENSOR_FRAME)
        pose = odometry.pose.pose
        pose.position.x, pose.position.y, pose.position.z = map(float, sensor_position)
        pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w = map(
            float, end_rotation)
        self.pose_pub.publish(odometry)
        self.world_pub.publish(self.cloud(ros_stamp, self.world_frame, world))
        self.sensor_pub.publish(self.cloud(ros_stamp, SENSOR_FRAME, sensor))

    @staticmethod
    def cloud(stamp, frame, points):
        values = np.zeros((len(points), 4), dtype=np.float32)
        values[:, :3] = points
        return create_cloud(Header(stamp=stamp, frame_id=frame), CLOUD_FIELDS, values)


def main():
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = UnitreeNavigationSource()
    stopping=[False]
    def request_stop(signum,frame):
        stopping[0]=True
    previous={sig:signal.signal(sig,request_stop) for sig in (signal.SIGINT,signal.SIGTERM)}
    try:
        while not stopping[0] and rclpy.ok():
            rclpy.spin_once(node,timeout_sec=.10)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
        for sig,handler in previous.items():signal.signal(sig,handler)


if __name__ == '__main__':
    main()
