#!/usr/bin/env python3
"""Fail-closed scan freshness gate after Humble's collision monitor."""

import math
import time
import json
import numpy as np

from geometry_msgs.msg import Point, Point32, PointStamped, PolygonStamped, Twist, TwistStamped
from visualization_msgs.msg import Marker
import rclpy
from rclpy.node import Node
from rclpy.executors import ExternalShutdownException
from rclpy.signals import SignalHandlerOptions
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import LaserScan, PointCloud2, PointField
from array import array
from collections import deque
from nav_msgs.msg import Odometry
from std_msgs.msg import Bool, String
from go2_navigation.runtime_guard import acquire_process_lock, spin_with_signals

from turn_clearance import braking_speed_scale, arc_collision_time
from observation_window import ForwardObservationWindow, bound_sparse_command, lidar_blind_outline
from raw_lidar_guard import RawLidarGuard
from unitree_near_guard import UnitreeNearGuard, decode_cloud
from reactive_safety import (OPEN_SPEED_LIMITS, ClearanceRecoveryHold, ClosingApproach, SafetyRecoveryRamp,
                             stop_zone_clear, close_clearance_scale, ObstacleGeometryCache,
                             motion_stop_reason, GaitStartupWindow, reverse_space_observed,
                             anticipated_clearance_limits, SmoothCautionLimits, measured_floor_rays,
                             GaitTransitionWindow, RejectedGaitEvidence)


class ScanSafetyGate(Node):
    def __init__(self):
        super().__init__('scan_safety_gate')
        self.max_age = self.declare_parameter('max_scan_age', 0.25).value
        self.command_timeout = self.declare_parameter('command_timeout', 0.2).value
        self.minimum_translation = float(self.declare_parameter('minimum_translation', .22).value)
        if not math.isfinite(self.minimum_translation) or self.minimum_translation <= 0.:
            raise ValueError('Minimum usable translation must be finite and positive')
        self.footprint_max_age = self.declare_parameter('max_footprint_age', 0.5).value
        rate = self.declare_parameter('publish_rate', 50.0).value
        scan_topic = self.declare_parameter('scan_topic', '/scan_safety').value
        from go2_navigation.safety_geometry import configured_protection
        nav_params = self.declare_parameter('nav_params', '').value
        front, rear, half_width = configured_protection(nav_params or None)
        self.point_model = (front, rear, half_width) == (0., 0., 0.)
        self.lidar_source = self.declare_parameter('lidar_source', 'hap').value
        self.motion_enabled = self.declare_parameter('motion_enabled', True).value
        if self.lidar_source not in ('hap', 'unitree'):
            raise ValueError('Unsupported lidar_source')
        self.raw_guard = RawLidarGuard(
            sensor_x=float(self.declare_parameter('raw_sensor_x', .14).value),
            front=max(front, .38), half_width=max(half_width, .15))
        unitree_near = self.declare_parameter('unitree_near_required', False).value
        self.unitree_required = bool(unitree_near) or self.lidar_source == 'unitree'
        self.near_monitor_only = self.declare_parameter('unitree_near_monitor_only', False).value
        if self.near_monitor_only:
            if self.lidar_source != 'unitree':
                raise ValueError('Near-field monitor-only mode requires Unitree L1')
            self.get_logger().warning('L1 原始近场独立刹车已关闭，常规扫描保护仍在运行')
        self.near_braking = self.unitree_required and not self.near_monitor_only
        self.unitree_guard = UnitreeNearGuard(front=max(front, .38), half_width=max(half_width, .15))
        self.stop_front = float(self.declare_parameter('stop_front', front).value)
        self.stop_rear = float(self.declare_parameter('stop_rear', rear).value)
        self.stop_width = float(self.declare_parameter('stop_half_width', half_width).value)
        self.approach = ClosingApproach(
            float(self.declare_parameter('approach_front', front).value),
            float(self.declare_parameter('approach_half_width', .50).value),
            float(self.declare_parameter('approach_time', 1.2).value))
        self.approach_observe_ms = 0.
        self.approach_pose_matched = False
        self.approach_height_points = None
        self.crossing_conflict = False
        self.crossing_pub = self.create_publisher(PointCloud2, '/navigation/crossing_motion', 1)
        self.sent_crossing = False
        self.inside_scan = 0
        self.inside_measured = None
        self.memory_required = bool(self.declare_parameter('memory_required', True).value)
        self.memory_received = self.memory_stamp = -1.e30
        self.memory_frame = None
        self.memory_supported = False
        self.memory_xy = np.empty((0, 2))
        self.ego_pose = None
        self.ego_frame = None
        self.recovery = SafetyRecoveryRamp(
            self.declare_parameter('recovery_linear_accel',.85).value,
            self.declare_parameter('recovery_angular_accel',1.80).value)
        self.turn_recovery = ClearanceRecoveryHold()
        self.translation_recovery = ClearanceRecoveryHold(clear_seconds=.08)
        self.rejected_evidence = RejectedGaitEvidence()
        self.rejected_gait_pub = self.create_publisher(TwistStamped, '/safety/rejected_gait', 1)
        self.contact_pub = self.create_publisher(PointStamped, '/safety/interrupted_contact', 1)
        self.contact_stamp = None
        self.gait_transition = GaitTransitionWindow(self.minimum_translation)
        self.away_scan = False
        self.straight_scan = False
        stop_geometry = (self.stop_front, self.stop_rear, self.stop_width,
                         self.approach.stop_front)
        if (not all(math.isfinite(x) for x in stop_geometry) or
                (any(x != 0. for x in stop_geometry) if self.point_model else
                 min(stop_geometry) <= 0.) or
                not all(math.isfinite(x) and x > 0. for x in (
                    self.approach.half_width, self.approach.horizon))):
            raise ValueError('Stop geometry must match the configured point/rectangle model')
        self.turn_half_length = float(self.declare_parameter('turn_half_length', max(front, rear)).value)
        self.turn_half_width = float(self.declare_parameter('turn_half_width', half_width).value)
        self.turn_margin = float(self.declare_parameter('turn_margin', 0.0).value)
        if min(self.max_age, self.command_timeout, self.footprint_max_age, rate) <= 0:
            raise ValueError('Scan safety gate limits must be positive')
        if not all(math.isfinite(x) for x in (
                self.turn_half_length, self.turn_half_width, self.turn_margin)
        ) or (any(x != 0. for x in (self.turn_half_length, self.turn_half_width,
                                   self.turn_margin)) if self.point_model else
              min(self.turn_half_length, self.turn_half_width) <= 0 or self.turn_margin < 0):
            raise ValueError('Turn geometry must match the configured point/rectangle model')
        self.command = Twist()
        self.planned_command=Twist();self.planned_received=-1.e30
        self.startup=GaitStartupWindow(self.minimum_translation)
        self.pose_history=deque(maxlen=32)
        self.command_received = self.scan_received = -1.e30
        self.scan_stamp = -1.e30
        self.front_observed = False
        self.rear_observed = False
        self.forward_window = ForwardObservationWindow()
        self.last_observed_command = (0., 0., 0.)
        self.last_sent_command = (0., 0., 0.)
        self.last_valid = None
        self.footprint_received = self.footprint_stamp = -1.e30
        self.footprint_supported = False
        self.last_footprint_valid = self.last_ready = None
        self.obstacle_points = []
        self.footprint_half_length = self.turn_half_length
        self.footprint_half_width = self.turn_half_width
        self.last_turn_clear = None
        self.last_diagnostic = -1.e30
        self.last_gait_transition = False
        self.geometry_cache = ObstacleGeometryCache()
        self.caution_envelope = SmoothCautionLimits()
        self.last_stop_reason = 'none'
        self.stop_pulses = 0
        self.max_step_ms = 0.
        self.ego_velocity = (0., 0., 0.)
        self.ego_received = self.ego_stamp = -1.e30
        self.diagnostics = self.create_publisher(String, '/safety/motion_diagnostics', 1)
        # Publish the same configured execution geometry used by the controller.
        # The existing RViz safety-marker display receives this diagnostic
        # sector. It never changes costmap occupancy or fabricates an object.
        self.visibility_markers = self.create_publisher(Marker, '/safety/navigation_fault_marker',
            QoSProfile(depth=3, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.last_visibility_marker=-math.inf
        self.body_footprint = self.create_publisher(
            PolygonStamped, '/safety/body_footprint', 1)
        self.output = self.create_publisher(Twist, '/cmd_vel_guarded', 1)
        self.motion_mode = self.create_publisher(
            Bool, '/go2/navigation_motion_enabled',
            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.motion_mode.publish(Bool(data=self.motion_enabled))
        self.status = self.create_publisher(
            Bool, '/safety/scan_valid',
            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.footprint_status = self.create_publisher(
            Bool, '/safety/footprint_valid',
            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.turn_status = self.create_publisher(
            Bool, '/safety/turn_clearance_valid',
            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.create_subscription(Twist, '/cmd_vel_safe', self.on_command, 1)
        self.create_subscription(Twist, '/cmd_vel_nav', self.on_planned_command, 1)
        self.create_subscription(Odometry, '/odom', self.on_odom, 1)
        latest_sensor = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        if self.memory_required:
            self.create_subscription(PointCloud2, '/safety/remembered_obstacles', self.on_memory,
                                     latest_sensor)
        self.create_subscription(LaserScan, scan_topic, self.on_scan, latest_sensor)
        if self.lidar_source == 'hap':
            self.create_subscription(PointCloud2, '/livox/lidar', self.on_raw_cloud, latest_sensor)
        if self.unitree_required:
            self.create_subscription(PointCloud2, '/utlidar/cloud', self.on_unitree_raw, latest_sensor)
            self.create_subscription(PointCloud2, '/utlidar/cloud_base', self.on_unitree_body, latest_sensor)
            self.native_constraints = self.create_publisher(
                PointCloud2, '/safety/native_near_constraints', qos_profile_sensor_data)
            self.create_timer(.05, self.publish_native_constraints)
        self.create_subscription(
            PolygonStamped, '/local_costmap/published_footprint', self.on_footprint,
            qos_profile_sensor_data)
        self.create_timer(1.0 / rate, self.step)
        self.create_timer(.1, self.publish_body_footprint)

    def publish_native_constraints(self):
        """Share the actual near-guard geometry for upstream candidate checks.

        This is a derived constraint snapshot, not a sensor/map observation.
        The header dates its computation; evidence_age retains the oldest
        receive age used by the authoritative guard. No free cells are written.
        """
        steady=time.monotonic();pose=self.unitree_pose(steady)
        valid=self.unitree_guard.reason(steady)=='none' and pose is not None
        points=self.unitree_guard.geometry(steady,pose) if valid else None
        valid=valid and points is not None
        msg=PointCloud2();msg.header.stamp=self.get_clock().now().to_msg()
        msg.header.frame_id=self.ego_frame if valid else 'unavailable'
        data=np.empty((0,3),dtype='<f4')
        if valid and len(points):
            c,s=math.cos(pose[2]),math.sin(pose[2])
            world=points@np.array([[c,s],[-s,c]])+pose[:2]
            age=max((steady-t for t,_,_ in self.unitree_guard.history),default=0.)
            data=np.column_stack((world,np.full(len(points),age))).astype('<f4')
        msg.height,msg.width,msg.point_step=1,len(data),12
        msg.row_step=msg.width*12;msg.is_dense=True
        msg.fields=[PointField(name=k,offset=i*4,datatype=PointField.FLOAT32,count=1)
                    for i,k in enumerate(('x','y','evidence_age'))]
        msg.data=array('B',data.tobytes());self.native_constraints.publish(msg)

    def publish_body_footprint(self):
        message = PolygonStamped()
        message.header.frame_id = 'base_link'
        message.header.stamp = self.get_clock().now().to_msg()
        message.polygon.points = [Point32(x=float(x), y=float(y)) for x, y in (
            (self.stop_front, self.stop_width), (self.stop_front, -self.stop_width),
            (-self.stop_rear, -self.stop_width), (-self.stop_rear, self.stop_width))]
        self.body_footprint.publish(message)
        if time.monotonic()-self.last_visibility_marker>=.5:
            self.last_visibility_marker=time.monotonic()
            if self.lidar_source == 'hap':
                self.publish_hap_blind_zone()
            if self.near_monitor_only:
                label = Marker()
                label.header.frame_id = 'base_link'
                label.ns = 'unitree_near_monitor_only'
                label.type = Marker.TEXT_VIEW_FACING
                label.pose.orientation.w = 1.
                label.pose.position.z = .55
                label.frame_locked = True
                label.scale.z = .085
                label.color.r, label.color.g, label.color.a = 1., .55, 1.
                label.text = 'L1 NEAR BRAKE OFF'
                label.lifetime.sec = 2
                self.visibility_markers.publish(label)
            elif self.unitree_required:
                contact = Marker()
                contact.header.frame_id = 'base_link'
                contact.ns = 'unitree_near_contact'; contact.id = 0
                contact.type = Marker.SPHERE_LIST; contact.action = Marker.ADD
                contact.pose.orientation.w = 1.; contact.frame_locked = True
                contact.scale.x = contact.scale.y = contact.scale.z = .035
                contact.color.r = 1.; contact.color.a = .9
                # A replaced snapshot, never a growing trail or clearing ray.
                points = self.unitree_guard.near_points if time.monotonic()-self.unitree_guard.received <= .2 else []
                contact.points = [Point(x=float(p[0]), y=float(p[1]), z=float(p[2])) for p in points[::max(1, len(points)//256)]]
                self.visibility_markers.publish(contact)

    def publish_hap_blind_zone(self):
        outline=Marker()
        outline.header.frame_id='livox_frame'
        outline.ns='hap_blind_zone';outline.id=0
        outline.type=Marker.LINE_STRIP;outline.action=Marker.ADD
        outline.pose.orientation.w=1.;outline.frame_locked=True
        outline.scale.x=.012
        outline.color.r=1.;outline.color.g=.65;outline.color.b=.05;outline.color.a=.8
        outline.points=[Point(x=float(x),y=float(y),z=-.10) for x,y in lidar_blind_outline()]
        self.visibility_markers.publish(outline)
        label=Marker()
        label.header.frame_id='livox_frame';label.ns='hap_blind_zone';label.id=1
        label.type=Marker.TEXT_VIEW_FACING;label.action=Marker.ADD
        label.pose.orientation.w=1.;label.pose.position.x=.35;label.pose.position.z=.08
        label.frame_locked=True;label.scale.z=.06;label.color=outline.color
        label.text='HAP <0.5m: NOT RELIABLE'
        self.visibility_markers.publish(label)

    def on_planned_command(self, command):
        self.planned_command,self.planned_received=command,time.monotonic()

    def on_command(self, command):
        self.command, self.command_received = command, time.monotonic()
        if all(abs(x) <= 1.e-6 for x in (
                command.linear.x, command.linear.y, command.angular.z)) and any(
                abs(x) > 1.e-6 for x in self.last_sent_command):
            self.step(event_driven=True)

    def on_scan(self, scan):
        self.away_scan = False
        self.straight_scan = False
        self.scan_received = time.monotonic()
        self.scan_stamp = scan.header.stamp.sec + scan.header.stamp.nanosec / 1.e9
        self.scan_time = scan.header.stamp
        observed = 0
        obstacle_points = []
        endpoint_heights = [] if len(scan.intensities)==len(scan.ranges) else None
        for i, distance in enumerate(scan.ranges):
            angle = scan.angle_min + i * scan.angle_increment
            if math.isfinite(distance) and scan.range_min <= distance <= scan.range_max:
                obstacle_points.append((distance * math.cos(angle), distance * math.sin(angle)))
                if endpoint_heights is not None:endpoint_heights.append(scan.intensities[i])
            if abs(angle) <= 0.35 and (
                    math.isinf(distance) and distance > 0 or
                    math.isfinite(distance) and scan.range_min <= distance <= scan.range_max):
                observed += 1
        self.front_observed = observed >= 2 and scan.header.frame_id == 'base_link'
        # HAP's nonrepetitive scan can leave the narrow forward sector empty
        # for one frame. Keep the age of the last REAL forward observation;
        # sparse frames do not refresh it or extend the 0.35 s safety limit.
        self.forward_window.observe(
            observed, self.scan_stamp, self.scan_received,
            supported_frame=scan.header.frame_id == 'base_link')
        if scan.header.frame_id != 'base_link':
            obstacle_points, endpoint_heights = [], None
        self.obstacle_points = obstacle_points
        self.endpoint_heights = endpoint_heights
        inside = [i for i,(x,y) in enumerate(obstacle_points)
                  if -self.stop_rear <= x <= self.stop_front and abs(y) <= self.stop_width]
        entered = bool(inside) and not self.inside_scan
        if bool(inside) != bool(self.inside_scan):
            self.last_diagnostic = -1.e30
        self.inside_scan = len(inside)
        self.inside_measured = (sum(math.isfinite(endpoint_heights[i]) for i in inside)
                                if endpoint_heights is not None else None)
        self.rear_observed = reverse_space_observed(
            self.obstacle_points+measured_floor_rays(scan),self.turn_half_length+self.turn_margin,
            self.turn_half_width+self.turn_margin)
        ego_fresh = (time.monotonic()-self.ego_received <= .5 and
                     abs(self.scan_stamp-self.ego_stamp) <= .5)
        observe_started = time.perf_counter()
        matched_pose=next((pose for stamp,pose in reversed(self.pose_history)
                           if abs(stamp-self.scan_stamp)<=.002),None)
        self.approach_pose_matched = matched_pose is not None
        self.approach_height_points = (sum(math.isfinite(h) for h in endpoint_heights)
                                       if endpoint_heights is not None else None)
        self.approach.observe(self.obstacle_points, self.scan_stamp,
                              self.ego_velocity if ego_fresh else (0., 0., 0.),matched_pose,endpoint_heights)
        self.approach_observe_ms = 1000.*(time.perf_counter()-observe_started)
        # Do not wait for the next velocity packet/timer to stop a new hazard.
        self.step(event_driven=True)
        motion = self.approach.crossing.world_motion
        if len(motion) or self.sent_crossing:
            # Odometry XY and velocity at acquisition. Withdraw a track on
            # its first miss, even if the following frame has no valid pose.
            msg = PointCloud2()
            msg.header.stamp = scan.header.stamp
            msg.header.frame_id = self.ego_frame or ''
            msg.height, msg.width, msg.point_step = 1, len(motion), 16
            msg.row_step = msg.width * msg.point_step
            msg.is_dense = True
            msg.fields = [PointField(name=k, offset=i*4, datatype=PointField.FLOAT32, count=1)
                          for i,k in enumerate(('x','y','vx','vy'))]
            msg.data = array('B', motion.tobytes())
            self.crossing_pub.publish(msg)
            self.sent_crossing = bool(len(motion))
        # Record the contact even when the upstream monitor already stopped.
        if entered:
            sample = next((i for i in inside if endpoint_heights is not None and
                           math.isfinite(endpoint_heights[i])), inside[0])
            x,y = obstacle_points[sample]
            self.get_logger().info(
                'Stop zone entered: stamp=%.6f bins=%d measured=%s sample_xy=(%.3f, %.3f)' %
                (self.scan_stamp, self.inside_scan, self.inside_measured, x, y),
                throttle_duration_sec=.25)

    def on_raw_cloud(self, message):
        stamp = message.header.stamp.sec + message.header.stamp.nanosec / 1.e9
        points = np.empty((0, 3))
        supported = message.header.frame_id == 'livox_frame' and message.height == 1
        try:
            fields = {f.name: f for f in message.fields}
            supported = supported and all(
                k in fields and fields[k].datatype == 7 and fields[k].count == 1 and
                fields[k].offset + 4 <= message.point_step for k in ('x', 'y', 'z'))
            if supported:
                dtype = np.dtype({'names': ['x', 'y', 'z'],
                    'formats': [('>f4' if message.is_bigendian else '<f4')] * 3,
                    'offsets': [fields[k].offset for k in ('x', 'y', 'z')],
                    'itemsize': message.point_step})
                data = np.frombuffer(message.data, dtype=dtype, count=message.width)
                points = np.column_stack([data[k] for k in ('x', 'y', 'z')])
        except (ValueError, TypeError):
            supported = False
        self.raw_guard.observe(points, stamp, time.monotonic(), supported)
        # Hazard reductions are immediate. Healthy raw packets need no second
        # full arc evaluation alongside the 50 Hz timer and scan callback.
        if self.raw_guard.condition != 'none':
            self.step(event_driven=True)

    def on_odom(self, message):
        velocity = message.twist.twist
        values = (velocity.linear.x, velocity.linear.y, velocity.angular.z)
        if message.child_frame_id == 'base_link' and all(math.isfinite(v) for v in values):
            self.ego_velocity = values
            self.ego_stamp = message.header.stamp.sec+message.header.stamp.nanosec/1.e9
            self.ego_received = time.monotonic()
            p,q = message.pose.pose.position,message.pose.pose.orientation
            if all(math.isfinite(v) for v in (p.x,p.y,q.x,q.y,q.z,q.w)) and (
                    q.x*q.x+q.y*q.y+q.z*q.z+q.w*q.w > .5):
                if self.ego_frame is not None and self.ego_frame != message.header.frame_id:
                    self.unitree_guard.invalidate()
                    self.pose_history.clear();self.approach.pose=None
                    self.approach.crossing.reset()
                self.ego_pose = (p.x,p.y,math.atan2(2*(q.w*q.z+q.x*q.y),
                                                  1-2*(q.y*q.y+q.z*q.z)))
                self.ego_frame = message.header.frame_id
                if self.pose_history and self.ego_stamp<self.pose_history[-1][0]:
                    self.pose_history.clear();self.approach.pose=None
                    self.approach.crossing.reset()
                if not self.pose_history or self.ego_stamp>self.pose_history[-1][0]:
                    self.pose_history.append((self.ego_stamp,self.ego_pose))

    def planned_gait_feasible(self, obstacles, remembered, half_length, half_width, age,
                             current, steady):
        """Check the complete intended gait, without raising any output speed."""
        plan=self.planned_command
        intended=(plan.linear.x,plan.linear.y,plan.angular.z)
        if not all(math.isfinite(v) for v in intended):return False
        caution=close_clearance_scale(obstacles,*intended,half_length,half_width)
        intended=tuple(caution*v for v in intended)
        ratio=braking_speed_scale(obstacles,*intended,half_length,half_width,max(0.,age), self.minimum_translation)
        ratio=min(ratio,self.approach.scale(intended[0],current,intended[1],intended[2],half_width))
        if self.near_braking:
            native,_=self.unitree_guard.motion_scale(*intended,steady,self.unitree_pose(steady),
                max(half_length,self.unitree_guard.front),max(half_width,self.unitree_guard.half_width), self.minimum_translation)
            ratio=min(ratio,native)
        if len(remembered) and math.hypot(*intended[:2])>1.e-6:
            reserved=max(0.,age,current-self.ego_stamp)
            contact=arc_collision_time(remembered,*intended,half_length,half_width,
                                       reserved+.20+self.approach.horizon)
            if math.isfinite(contact):
                ratio=min(ratio,max(0.,min(1.,(contact-reserved-.20)/self.approach.horizon)))
        return (math.hypot(*intended[:2])*ratio>=self.minimum_translation-1.e-6 and
                self.approach.moving_clear(*(ratio*v for v in intended),max(0.,age),
                                           half_length,half_width))

    def straight_transition_clear(self, speed, hit, requested, plan, bounds, remembered):
        """Check a single scan of reduced forward motion with yaw removed."""
        current, steady, obstacles, length, width, age = bounds
        x, y = hit
        # Only a flank outside the straight corridor, with measured yaw
        # already pointing away. Never initiate motion or a new direction.
        if not (self.gait_transition.armed and x > length+.25 and abs(y) > width+.025 and
                self.ego_velocity[0] >= self.minimum_translation and self.ego_velocity[2]*y < 0. and
                self.last_sent_command[0] >= speed and
                (self.straight_scan or (self.gait_transition.below_since is None and
                                         speed >= .90*self.minimum_translation))):
            return False
        for vx, vy, yaw in (requested, (plan.linear.x, plan.linear.y, plan.angular.z)):
            if not (vx >= self.minimum_translation and abs(vy) <= 1.e-6 and
                    yaw*y > 0. and abs(yaw) <= .25):
                return False
        candidate = (speed, 0., 0.)
        if (self.check_recovery_arc(self.ego_velocity, *bounds)[0] < 1. or
                self.check_recovery_arc(candidate, *bounds)[0] < 1. or
                self.approach.scale(speed, current, path_half_width=width) < 1.):
            return False
        reserve = max(age, current-self.ego_stamp, 0.) + .20 + self.approach.horizon
        return not math.isfinite(arc_collision_time(remembered, *candidate, length, width, reserve))

    def on_unitree(self, message, kind):
        guard = self.unitree_guard
        try:
            expected = 'utlidar_lidar' if kind == 'raw' else 'base_link'
            if message.header.frame_id != expected:
                raise ValueError('Unexpected Unitree cloud frame')
            points, keys = decode_cloud(message)
            stamp = message.header.stamp.sec + message.header.stamp.nanosec / 1.e9
            received = time.monotonic()
            if kind == 'raw':
                guard.observe_raw(points, keys, stamp, received, self.unitree_pose(received))
            else:
                guard.observe_body(points, keys, stamp, received)
        except (ValueError, TypeError, BufferError):
            guard.invalidate()
        if guard.reason(time.monotonic()) != 'none' or (kind == 'raw' and len(guard.near_points)):
            self.step(event_driven=True)

    def unitree_pose(self, steady):
        now = self.get_clock().now().nanoseconds/1.e9
        return self.ego_pose if (steady-self.ego_received <= .5 and
                                -.05 <= now-self.ego_stamp <= .5) else None

    def on_unitree_raw(self, message):
        self.on_unitree(message, 'raw')

    def on_unitree_body(self, message):
        self.on_unitree(message, 'body')

    def on_memory(self,message):
        if not self.memory_required:return
        self.memory_received = time.monotonic()
        self.memory_stamp = message.header.stamp.sec+message.header.stamp.nanosec/1.e9
        self.memory_frame = message.header.frame_id
        fields = {f.name:f for f in message.fields}
        self.memory_supported = (self.memory_frame != 'unavailable' and message.height==1 and
                                 all(k in fields and fields[k].datatype==7 for k in ('x','y')))
        if self.memory_supported:
            try:
                dtype=np.dtype({'names':['x','y'],'formats':['>f4' if message.is_bigendian else '<f4']*2,
                                'offsets':[fields[k].offset for k in ('x','y')],
                                'itemsize':message.point_step})
                points=np.frombuffer(message.data,dtype=dtype,count=message.width)
                xy = np.column_stack((points['x'], points['y']))
                self.memory_xy = xy[np.isfinite(xy).all(axis=1)]
            except (ValueError,TypeError):
                self.memory_supported=False

    def on_footprint(self, message):
        self.footprint_received = time.monotonic()
        stamp = message.header.stamp
        self.footprint_stamp = stamp.sec + stamp.nanosec / 1.e9
        self.footprint_supported = (
            message.header.frame_id in ('base_link', 'odom_lio', 'odom') and
            len(message.polygon.points) >= 3 and all(
                math.isfinite(p.x) and math.isfinite(p.y) for p in message.polygon.points))
        if self.footprint_supported:
            points = message.polygon.points
            cx = sum(p.x for p in points) / len(points)
            cy = sum(p.y for p in points) / len(points)
            lengths = [math.hypot(points[(i+1) % len(points)].x-p.x,
                                  points[(i+1) % len(points)].y-p.y)
                       for i, p in enumerate(points)]
            # The Nav2 footprint is a centered rectangle, possibly expressed
            # in odom. Edge lengths are invariant to that frame's pose.
            if len(points) == 4 and abs(lengths[0]-lengths[2]) < .01 and (
                    abs(lengths[1]-lengths[3]) < .01):
                length, width = max(lengths)/2., min(lengths)/2.
            else:
                length = width = max(math.hypot(p.x-cx, p.y-cy) for p in points)
            if self.point_model:
                # Reject a mixed configuration instead of silently restoring
                # a body-sized envelope from the costmap's published polygon.
                self.footprint_supported = max(length, width) <= 1.e-6
                self.footprint_half_length = self.footprint_half_width = 0.
                return
            self.footprint_half_length = max(self.turn_half_length, length)
            self.footprint_half_width = max(self.turn_half_width, width)

    def check_recovery_arc(self, command, current, steady, obstacles, length, width, age):
        # Ramping can change curvature. Every candidate must pass the same
        # moving-contact, static, memory and native checks at its actual speed.
        ratio = self.approach.braking_scale(*command,current,length,width,self.minimum_translation)
        ratio = min(ratio,braking_speed_scale(
            obstacles,*command,length,width,max(0.,age), self.minimum_translation))
        native = 1.
        if self.near_braking:
            native, _ = self.unitree_guard.motion_scale(
                *command, steady, self.unitree_pose(steady),
                max(length,self.unitree_guard.front),
                max(width,self.unitree_guard.half_width), self.minimum_translation)
            ratio=min(ratio,native)
        # Recheck forward closing motion at the actual combined speed.
        if (0. < ratio < 1. and not self.approach.moving_clear(
                *(ratio*v for v in command), max(0.,age), length, width)):
            ratio = 0.
        return ratio,native

    def publish_contact_hint(self, index):
        # Give DWB the limiting endpoint before a full stop. The existing
        # 400 ms preference expires from acquisition, even on repeated ticks.
        if (self.approach.pose is None or not self.ego_frame or
                self.contact_stamp == self.scan_stamp or self.approach.rates[index] > .2):
            return
        x, y = self.obstacle_points[index]
        ox, oy, yaw = self.approach.pose
        c, s = math.cos(yaw), math.sin(yaw)
        hint = PointStamped()
        hint.header.frame_id = self.ego_frame
        hint.header.stamp = self.scan_time
        hint.point.x = ox + c*x - s*y
        hint.point.y = oy + s*x + c*y
        self.contact_pub.publish(hint)
        self.contact_stamp = self.scan_stamp

    def step(self, event_driven=False):
        step_started = time.perf_counter()
        steady = time.monotonic()
        current = self.get_clock().now().nanoseconds / 1.e9
        age = current - self.scan_stamp
        valid = (self.forward_window.fresh(current, steady, self.max_age) and
                 -0.1 <= age <= self.max_age and
                 steady - self.scan_received <= self.max_age)
        if valid != self.last_valid:
            self.status.publish(Bool(data=bool(valid)))
            self.last_valid = valid
        footprint_age = current - self.footprint_stamp
        footprint_valid = (
            self.footprint_supported and -0.1 <= footprint_age <= self.footprint_max_age and
            steady - self.footprint_received <= self.footprint_max_age)
        if footprint_valid != self.last_footprint_valid:
            self.footprint_status.publish(Bool(data=bool(footprint_valid)))
            self.last_footprint_valid = footprint_valid
        memory_valid = (not self.memory_required or (
            self.memory_supported and self.ego_pose is not None and self.memory_frame==self.ego_frame and
            steady-self.memory_received<=.75 and -.05<=current-self.memory_stamp<=.75 and
            steady-self.ego_received<=.5 and -.05<=current-self.ego_stamp<=.5))
        unitree_reason = self.unitree_guard.reason(steady) if self.unitree_required else 'disabled'
        # Monitor mode excludes raw geometry from motion decisions, while
        # retaining stream, factory transform and pose validity checks.
        if self.near_monitor_only and unitree_reason == 'none':
            pose = self.unitree_pose(steady)
            if pose is None or self.unitree_guard.geometry(steady, pose) is None:
                unitree_reason = 'unitree_pose_unavailable'
        raw_reason = (unitree_reason if self.lidar_source == 'unitree' else
                      self.raw_guard.reason(current, steady))
        raw_valid = raw_reason == 'none'
        unitree_valid = not self.unitree_required or unitree_reason == 'none'
        ready = valid and footprint_valid and memory_valid and raw_valid and unitree_valid
        if ready != self.last_ready:
            self.get_logger().info('Motion gate %s (scan=%s, footprint=%s, memory=%s, raw=%s, unitree=%s)' % (
                'ready' if ready else 'closed', bool(valid), bool(footprint_valid), bool(memory_valid),
                raw_reason, unitree_reason))
            self.last_ready = ready
            # Capture short freshness failures on the transition itself; a
            # half-second diagnostic timer can miss the entire stop pulse.
            self.last_diagnostic = -1.e30
        fresh_command = steady - self.command_received <= self.command_timeout
        finite_command = all(math.isfinite(x) for x in (
            self.command.linear.x, self.command.linear.y, self.command.angular.z))
        candidate = self.command if self.motion_enabled and ready and fresh_command and finite_command else Twist()
        sparse_bounded = False
        if not self.front_observed:
            bounded = bound_sparse_command(
                (candidate.linear.x, candidate.linear.y, candidate.angular.z),
                self.last_observed_command)
            candidate = Twist()
            candidate.linear.x, candidate.linear.y, candidate.angular.z = bounded
            sparse_bounded = True
        requested = (candidate.linear.x, candidate.linear.y, candidate.angular.z)
        half_length = self.footprint_half_length+self.turn_margin
        half_width = self.footprint_half_width+self.turn_margin
        self.geometry_cache.update(
            self.obstacle_points, self.memory_xy, self.ego_pose,
            self.memory_required and self.memory_supported and self.memory_frame == self.ego_frame)
        remembered = self.geometry_cache.remembered_array
        obstacles = self.geometry_cache.combined_array
        moving = any(abs(v) > 1.e-6 for v in requested)
        # A zero command needs freshness checks and immediate publication,
        # but no predicted walking/turning arc. Avoid starving scan callbacks
        # with repeated conversions of thousands of remembered points at rest.
        measured_speed=math.hypot(*self.ego_velocity[:2])
        # A new turn command can precede the measured change in heading.
        # Retain the original limits for that transition and for delayed odometry.
        allow_straight_pass = (ready and steady-self.ego_received <= .15
                               and -.05 <= current-self.ego_stamp <= .15
                               and requested[0] > 0. and abs(requested[1]) <= .03
                               and abs(requested[2]) <= .10)
        soft_target=(anticipated_clearance_limits(obstacles,half_length,half_width,
            *self.ego_velocity,pure_turn=math.hypot(*requested[:2])<.01 and abs(requested[2])>1.e-6,
            allow_straight_pass=allow_straight_pass)
            if moving else OPEN_SPEED_LIMITS)
        soft_limits=self.caution_envelope.update(soft_target,steady,measured_speed,self.ego_velocity[2],
            ready and moving and steady-self.ego_received<=.15)
        input_speed=math.hypot(*requested[:2])
        caution=min(1.,soft_limits[0]/input_speed if input_speed>1.e-6 else 1.,
                    soft_limits[1]/abs(requested[2]) if abs(requested[2])>1.e-6 else 1.)
        # Only the soft envelope is smoothed. The full resulting command is
        # checked immediately below against every braking and stop constraint.
        requested = tuple(caution*x for x in requested)
        braking = braking_speed_scale(
            obstacles, *requested, half_length, half_width, max(0., age), self.minimum_translation) if moving else 1.
        unitree_scale, unitree_motion_reason = (self.unitree_guard.motion_scale(
            *requested, steady, self.unitree_pose(steady),
            max(half_length, self.unitree_guard.front),
            max(half_width, self.unitree_guard.half_width), self.minimum_translation)
            if self.near_braking else (1., 'disabled'))
        turn_clear = braking > 0. and unitree_scale > 0.
        if turn_clear != self.last_turn_clear:
            self.turn_status.publish(Bool(data=turn_clear))
            if not turn_clear and moving:
                blockers = []
                if braking <= 0.:
                    for label, points in (('safety scan', self.obstacle_points),
                                          ('obstacle memory', remembered)):
                        if braking_speed_scale(points, *requested, half_length, half_width,
                                               max(0., age), self.minimum_translation) <= 0.:
                            blockers.append(label)
                    if not blockers:
                        blockers.append('combined safety scan and obstacle memory')
                if unitree_scale <= 0.:
                    blockers.append(unitree_motion_reason)
                self.get_logger().info(
                    'Braking arc blocked for vx=%.3f m/s, vy=%.3f m/s, wz=%.3f rad/s (%s)' %
                    (*requested, ', '.join(blockers)))
            self.last_turn_clear = turn_clear
        hard_clear = stop_zone_clear(
            obstacles, self.stop_front, self.stop_rear, self.stop_width)
        reverse_visible = self.command.linear.x >= -1.e-6 or self.rear_observed
        permitted = (self.motion_enabled and ready and fresh_command and finite_command and
                     turn_clear and hard_clear and reverse_visible)
        plan=self.planned_command
        plan_speed=math.hypot(plan.linear.x,plan.linear.y)
        input_speed=math.hypot(self.command.linear.x,self.command.linear.y)
        ramp_speed=min(input_speed,max(math.hypot(*self.last_sent_command[:2]),.01))
        plan_fresh=steady-self.planned_received<=self.command_timeout
        # A slowdown during a turn must not restart the longer startup timer.
        needs_startup=(self.gait_transition.below_since is None and
            ramp_speed<self.minimum_translation and input_speed>1.e-6 and
            math.isfinite(plan_speed) and plan_speed>=self.minimum_translation and plan_fresh and
            self.command.linear.x*plan.linear.x+self.command.linear.y*plan.linear.y>0.)
        full_gait_feasible=bool(permitted and needs_startup and self.planned_gait_feasible(
            obstacles,remembered,half_length,half_width,age,current,steady))
        startup_allowed=bool(self.startup.eligible(ramp_speed,plan_speed,
            plan_fresh and full_gait_feasible,steady) and full_gait_feasible)
        scan_hit = []
        scan_approach = (self.approach.scale(
            requested[0], current, requested[1], requested[2], half_width,
            first_hit=scan_hit) if permitted else 1.)
        ratio = min(braking, unitree_scale, scan_approach) if permitted else 0.
        memory_scale = 1.
        if len(remembered) and math.hypot(requested[0],requested[1])>1.e-6:
            memory_pose_age=max(0.,age,current-self.ego_stamp)
            contact=arc_collision_time(remembered,*requested,half_length,half_width,
                                       memory_pose_age+.20+self.approach.horizon)
            if math.isfinite(contact):
                memory_scale=max(0.,min(1.,(contact-memory_pose_age-.20)/self.approach.horizon))
            ratio=min(ratio,memory_scale)
        turning = (fresh_command and finite_command and
                   math.hypot(self.command.linear.x, self.command.linear.y) <= 1.e-6 and
                   abs(self.command.angular.z) > 1.e-6)
        safe = tuple(ratio*x for x in requested)
        # A safety-limited trajectory below the usable walking speed is
        # infeasible, not a new steady walking command. Do not raise it to the
        # minimum: that would violate the contact prediction. Ordinary startup
        # ramps (no safety reduction) must still cross this range normally.
        safe_speed = math.hypot(safe[0], safe[1])
        # A fast command can be cut substantially while the resulting speed
        # is only just below gait. Keep that exact reduction briefly when
        # already steering away. No new allowance for hard braking, memory
        # constraints, moving returns, an unobserved front or stale intent.
        # At 50 Hz the same 15 Hz scan is evaluated multiple times.
        # Only continue a reduction actually sent on this scan. The
        # receipt deadline never moves, even if the timer fires early.
        scan_elapsed = steady - self.scan_received
        same_scan = self.away_scan and 0. <= scan_elapsed <= 1./15.
        evidence_age = .20 if same_scan else .15
        scan_slowdown = (
            permitted and .30 <= ratio < .75 and bool(scan_hit) and
            memory_scale >= 1. and self.approach.closing == 0. and
            not self.approach.crossing.points and self.front_observed and
            self.approach.pose is not None and 0. <= age <= evidence_age and
            plan_fresh and steady-self.planned_received <= .10 and
            steady-self.ego_received <= .15 and -.05 <= current-self.ego_stamp <= evidence_age)
        away_turn = (scan_slowdown and (same_scan or safe_speed < self.minimum_translation) and
            self.gait_transition.turning_away(
                safe_speed, self.obstacle_points[scan_hit[0][0]][1], requested,
                (plan.linear.x, plan.linear.y, plan.angular.z), self.last_sent_command,
                self.ego_velocity))
        braking_clear = braking >= 1.-1.e-6
        if same_scan and away_turn:
            # The upstream request may still be at cruise while the base
            # has already slowed. Keep every original speed cap. Only if
            # approach is strictly more restrictive than braking, check
            # the actual motion and the last output as well as the final
            # command below. Any binding brake or new observation wins.
            # Preserve steering curvature while capping forward speed.
            # The recovery ramp and final sweep still bound yaw independently.
            if safe[0] > self.last_sent_command[0]:
                scale = self.last_sent_command[0] / safe[0]
                safe = tuple(v * scale for v in safe)
                safe_speed = math.hypot(*safe[:2])
            bounds = (current, steady, obstacles, half_length, half_width, age)
            braking_clear = (scan_approach < braking and
                self.check_recovery_arc(self.ego_velocity, *bounds)[0] >= 1. and
                self.check_recovery_arc(self.last_sent_command, *bounds)[0] >= 1.)
        # Full-gait samples still count as walking while yaw crosses zero
        # between posts. Require the away turn on every sub-gait sample.
        straighten = False
        if (scan_slowdown and not away_turn and braking_clear and unitree_scale >= 1. and
                .8*self.minimum_translation <= safe_speed < self.minimum_translation and
                0. <= scan_elapsed <= 1./15. and not self.translation_recovery.blocked):
            bounds = (current, steady, obstacles, half_length, half_width, age)
            straighten = self.straight_transition_clear(
                safe_speed, self.obstacle_points[scan_hit[0][0]], requested, plan, bounds, remembered)
        transition_allowed=self.gait_transition.eligible(safe_speed,steady,
            permitted and (ratio>=.75 or scan_slowdown) and braking_clear and
            unitree_scale>=1.-1.e-6 and self.approach.closing<=.2 and
            math.hypot(*self.last_sent_command[:2])>1.e-6,
            math.hypot(*self.last_sent_command[:2]), allow_dip=ratio>=.75 or away_turn or straighten,
            finishing_scan=bool(same_scan and away_turn and scan_elapsed > 1./15. - .020))
        if straighten and transition_allowed:
            safe = (safe_speed, 0., 0.)
        if transition_allowed!=self.last_gait_transition:
            self.last_diagnostic=-1.e30
            self.last_gait_transition=transition_allowed
        below_gait = (permitted and (ratio < 1.-1.e-6 or caution < 1.-1.e-6) and
                      1.e-6 < safe_speed < self.minimum_translation-1.e-6 and
                      not (startup_allowed or transition_allowed))
        translating = (fresh_command and finite_command and
                       math.hypot(self.command.linear.x, self.command.linear.y) > 1.e-6)
        previously_translating = math.hypot(*self.last_sent_command[:2]) > 1.e-6
        if ready and ((translating and moving and (not turn_clear or ratio <= 1.e-6 or below_gait))
                      or (previously_translating and not hard_clear)):
            self.translation_recovery.block()
        # A single clear scan cannot release the stop. Advance the hold using
        # fresh scan stamps so timer ticks cannot turn one frame into clearance.
        translation_can_move = translating and permitted and safe_speed > 1.e-6 and not below_gait
        translation_waiting = not self.translation_recovery.allows(
            translation_can_move, True, self.scan_stamp, observed=self.front_observed)
        # During a walk-to-pivot handoff the smoother can still carry a
        # little forward velocity. A soft yaw limit can then put translation
        # below the gait floor. Drop that residual, never start or reverse a
        # turn here. Both the incoming arc and the actual pivot must be safe.
        pivot_handoff = (
            below_gait and ratio >= 1. and caution < 1. and
            self.front_observed and age <= .15 and self.approach.closing <= 0. and
            0. < self.command.linear.x < self.minimum_translation and
            abs(self.command.linear.y) <= 1.e-6 and plan_speed <= 1.e-6 and
            plan_fresh and steady-self.planned_received <= .10 and
            steady-self.ego_received <= .15 and -.05 <= current-self.ego_stamp <= .15 and
            math.isfinite(plan.angular.z) and safe[2]*plan.angular.z > 0. and
            safe[2]*self.last_sent_command[2] > 0.)
        if pivot_handoff:
            _, pivot_cap = anticipated_clearance_limits(
                obstacles, half_length, half_width, *self.ego_velocity, pure_turn=True)
            yaw = min(abs(safe[2]), abs(plan.angular.z),
                      abs(self.last_sent_command[2]), pivot_cap)
            safe = (0., 0., math.copysign(yaw, safe[2]))
            turning = True
        elif below_gait or translation_waiting:
            safe = (0., 0., 0.)
        limited = not permitted or ratio < 1. or caution < 1. or translation_waiting
        output = Twist()
        recovered, ramp_armed = self.recovery.preview(safe, steady, limited)
        # Axis-wise recovery changes curvature. Check that exact command, then
        # uniformly reduce the checked arc; never emit an unchecked transition.
        final_ratio = 1. if permitted else 0.
        unitree_recovery_scale = 1.
        has_motion = self.approach.closing > 0.
        if (recovered != safe or has_motion or pivot_handoff or
                ((away_turn or straighten) and transition_allowed)) and any(
                abs(x) > 1.e-6 for x in recovered) and permitted:
            bounds=(current,steady,obstacles,half_length,half_width,age)
            final_ratio,unitree_recovery_scale=self.check_recovery_arc(recovered,*bounds)
            if pivot_handoff and final_ratio < 1.:
                final_ratio = 0.
            # A blocked interpolation need not veto a smaller command on
            # the original safe arc. Never bypass the initial hold, gait,
            # fresh data, or actual braking checks. Pure turns need no retry.
            if (final_ratio<1. and abs(safe[2])>1.e-6 and math.hypot(*safe[:2])>1.e-6):
                curve=self.recovery.same_arc(safe,recovered)
                if (math.hypot(*curve[:2])>math.hypot(*recovered[:2])*final_ratio+1.e-6
                        and (startup_allowed or math.hypot(*curve[:2])>=self.minimum_translation)):
                    checked_curve,native_curve=self.check_recovery_arc(curve,*bounds)
                    if checked_curve>=1.:
                        recovered,final_ratio,unitree_recovery_scale=curve,checked_curve,native_curve
        checked = tuple(final_ratio*x for x in recovered)
        checked_speed = math.hypot(checked[0], checked[1])
        if (final_ratio < 1.-1.e-6 and 1.e-6 < checked_speed < self.minimum_translation-1.e-6
                and not startup_allowed):
            checked = (0., 0., 0.)
            below_gait = True
        if permitted and translating and final_ratio < 1. and not any(checked):
            self.translation_recovery.block()
        # A moving return can veto a pivot only at the final arc check. Test
        # the ramp even while waiting, so that a second veto resets clearance.
        # Timer ticks on the same laser frame are not new observations.
        turn_can_move = permitted and ratio > 1.e-6 and final_ratio > 1.e-6 and abs(checked[2]) > 1.e-6
        # A closing return can alternate with clear scans during a pivot.
        # After that veto require four clean observations at the nominal
        # 15 Hz before accelerating again. Static stops keep the usual hold.
        if turning and permitted and final_ratio <= 1.e-6 and has_motion:
            self.turn_recovery.block(minimum_clear=.18)
        turn_released = self.turn_recovery.allows(turning, turn_can_move, self.scan_stamp)
        turn_waiting = turning and turn_can_move and not turn_released
        if not turn_released:
            checked = (0., 0., 0.)
            ramp_armed = True
        if math.hypot(*checked[:2])<=1.e-6:
            self.gait_transition.reset()
        output.linear.x, output.linear.y, output.angular.z = checked
        command = (output.linear.x, output.linear.y, output.angular.z)
        reason = motion_stop_reason(valid, footprint_valid, memory_valid, fresh_command,
                                    finite_command, hard_clear, turn_clear)
        if not raw_valid:
            reason = raw_reason
        if not unitree_valid:
            reason = unitree_reason
        elif unitree_scale <= 0.:
            reason = unitree_motion_reason
        if not self.motion_enabled:
            reason = 'motion_disabled'
        if reason == 'none' and below_gait and not pivot_handoff:
            reason = 'execution_below_gait'
        if reason == 'none' and not reverse_visible:
            reason = 'rear_unobserved'
        if reason == 'none' and turn_waiting:
            reason = 'turn_recovery_wait'
        if reason == 'none' and translation_waiting:
            reason = 'translation_recovery_wait'
        input_moving = any(abs(x) > 1.e-6 for x in (
            self.command.linear.x, self.command.linear.y, self.command.angular.z))
        if reason == 'none' and input_moving and not any(abs(x) > 1.e-6 for x in command):
            if memory_scale <= 1.e-6:
                reason = 'memory_contact'
            elif ratio <= 1.e-6:
                reason = 'approach_contact'
            elif final_ratio <= 1.e-6:
                reason = ('unitree_recovery_arc_blocked' if unitree_recovery_scale <= 1.e-6
                          else 'recovery_arc_blocked')
            elif sparse_bounded and not any(abs(x) > 1.e-6 for x in requested):
                reason = 'forward_observation_pending'
            else:
                reason = 'recovery_ramp'
        stop_pulse = (input_moving and not any(abs(x) > 1.e-6 for x in command) and
                      any(abs(x) > 1.e-6 for x in self.last_sent_command))
        if stop_pulse:
            self.stop_pulses += 1
        if (permitted and plan_fresh and plan.linear.x > 0. and self.command.linear.x > 0.
                and scan_hit and scan_approach < 1. and
                (reason == 'execution_below_gait' or
                 (command[0] > 0. and scan_approach == ratio and
                  safe_speed <= self.minimum_translation + .06))):
            self.publish_contact_hint(scan_hit[0][0])
        if (ready and plan_fresh and fresh_command and input_moving and not any(command)
                and reason in ('execution_below_gait', 'approach_contact', 'recovery_arc_blocked',
                               'unitree_recovery_arc_blocked', 'braking_arc_blocked',
                               'unitree_braking_arc_blocked', 'memory_contact')):
            planned = (plan.linear.x, plan.linear.y, plan.angular.z)
            smoothed = (self.command.linear.x, self.command.linear.y, self.command.angular.z)
            # A persistent below-gait stop may prevent the smoother from
            # ever reaching the plan. Check that plan separately before
            # asking DWB to replace it. This feedback never releases a stop.
            plan_blocked = False
            if (reason == 'execution_below_gait' and permitted and
                    self.rejected_evidence.stamp != self.scan_stamp and
                    plan_speed >= self.minimum_translation and
                    planned[0]*smoothed[0] + planned[1]*smoothed[1] > 0. and
                    not self.rejected_evidence.matches(planned, smoothed)):
                plan_blocked = (not full_gait_feasible if needs_startup else
                                not self.planned_gait_feasible(
                                    obstacles, remembered, half_length, half_width, age, current, steady))
            if self.rejected_evidence.observe(self.scan_stamp, planned, smoothed,
                                              plan_blocked=plan_blocked):
                feedback = TwistStamped()
                feedback.header.frame_id = 'base_link'
                feedback.header.stamp = self.get_clock().now().to_msg()
                feedback.twist = plan
                self.rejected_gait_pub.publish(feedback)
        reason_changed = reason != self.last_stop_reason
        # Keep the crossing advisory as early as the independent native guard
        # even with a shorter stop polygon. It never caps the command.
        advisory_front = max(half_length, self.unitree_guard.front) if self.unitree_required else half_length
        crossing_contact = (self.approach.crossing.contact(
            *requested, advisory_front, half_width, self.approach.crossing.horizon)
            if moving else math.inf)
        crossing_conflict = math.isfinite(crossing_contact)
        if crossing_conflict != self.crossing_conflict:
            self.crossing_conflict = crossing_conflict
            self.last_diagnostic = -1.e30
        if reason_changed and input_moving and reason != 'none':
            raw_inside=sum(abs(x)<=half_length and abs(y)<=half_width
                           for x,y in self.obstacle_points)
            memory_inside=int(np.count_nonzero((np.abs(remembered[:,0])<=half_length)&
                                              (np.abs(remembered[:,1])<=half_width)))
            self.get_logger().info(
                'Motion limited: %s, scan_age=%.3f s, input=(%.3f, %.3f), output=(%.3f, %.3f), '
                'inside_scan=%d inside_memory=%d measured_inside=%s crossing_ttc=%s '
                'scales(caution/braking/approach/native/recovery)='
                '(%.3f/%.3f/%.3f/%.3f/%.3f), closing=%.3f m/s startup=%s' %
                (reason, age, self.command.linear.x, self.command.angular.z,
                 command[0], command[2],raw_inside,memory_inside,
                 self.inside_measured, round(crossing_contact,3) if crossing_conflict else None,
                 caution,braking,ratio,unitree_scale,final_ratio,self.approach.closing,
                 startup_allowed), throttle_duration_sec=.5)
        self.last_stop_reason = reason
        step_ms = 1000. * (time.perf_counter() - step_started)
        self.max_step_ms = max(self.max_step_ms, step_ms)
        if stop_pulse or reason_changed or steady-self.last_diagnostic >= .5:
            self.last_diagnostic = steady
            self.diagnostics.publish(String(data=json.dumps({
                'scan_valid': bool(valid), 'footprint_valid': bool(footprint_valid),
                'raw_lidar_valid': raw_valid, 'raw_lidar_reason': raw_reason,
                'unitree_required': self.unitree_required, 'unitree_reason': unitree_reason,
                'unitree_policy': 'monitor_only' if self.near_monitor_only else 'directional_braking_v2',
                'unitree_near_braking': self.near_braking,
                'unitree_braking_scale': round(unitree_scale, 3),
                'unitree_motion_reason': unitree_motion_reason,
                'unitree_recovery_scale': round(unitree_recovery_scale, 3),
                'unitree_near_returns': len(self.unitree_guard.near_points),
                'unitree_receive_age': round(steady-self.unitree_guard.received, 3) if self.unitree_required and math.isfinite(self.unitree_guard.received) else None,
                'unitree_transform_error_m': self.unitree_guard.calibration_error if math.isfinite(self.unitree_guard.calibration_error) else None,
                'raw_forward_returns': self.raw_guard.forward_returns,
                'raw_near_returns': self.raw_guard.near_returns,
                'raw_age': round(current-self.raw_guard.stamp, 3) if self.lidar_source == 'hap' else None,
                'lidar_source': self.lidar_source,
                'motion_enabled': self.motion_enabled,
                'hardware_blind_range_m': .5 if self.lidar_source == 'hap' else None,
                'front_observed': bool(self.front_observed),
                'soft_caution_limits': list(soft_limits), 'soft_caution_target': list(soft_target),
                'rear_observed': bool(self.rear_observed), 'sparse_bounded': sparse_bounded,
                'memory_enabled': self.memory_required,
                'memory_valid': bool(memory_valid), 'remembered_points': len(remembered),
                'memory_age': round(current-self.memory_stamp, 3),
                'memory_receive_age': round(steady-self.memory_received, 3),
                'odom_age': round(current-self.ego_stamp, 3),
                'odom_receive_age': round(steady-self.ego_received, 3),
                'footprint_age': round(footprint_age, 3),
                'footprint_receive_age': round(steady-self.footprint_received, 3),
                'command_receive_age': round(steady-self.command_received, 3),
                'memory_approach_scale': round(memory_scale,3),
                'scan_approach_scale': round(scan_approach,3),
                'command_fresh': bool(fresh_command), 'hard_zone_clear': bool(hard_clear),
                'turn_clear': bool(turn_clear), 'scan_age': round(age, 3),
                'scan_memory_braking_scale': round(braking, 3),
                'caution_scale': round(caution, 3), 'approach_braking_scale': round(ratio, 3),
                'recovery_check_scale': round(final_ratio, 3),
                'external_closing_speed': round(self.approach.closing, 3),
                'crossing_points': len(self.approach.crossing.points),
                'crossing_contact_from_scan_s': round(crossing_contact,3) if crossing_conflict else None,
                'scan_bins_inside_stop_zone': self.inside_scan,
                'measured_inside_stop_zone': self.inside_measured,
                'below_gait_after_safety': bool(below_gait),
                'pivot_handoff': bool(pivot_handoff),
                'startup_policy':'verified_intent_window_v1',
                'startup_allowed':startup_allowed,
                'gait_transition_allowed':bool(transition_allowed),
                'away_turn_transition':bool(away_turn and transition_allowed),
                'straight_transition':bool(straighten and transition_allowed),
                'pivot_edge_reassignments':self.approach.edge_reassignments,
                'away_turn_same_scan':bool(same_scan and away_turn and transition_allowed),
                'planned_receive_age':round(steady-self.planned_received,3),
                'planned':[plan.linear.x,plan.angular.z],
                'collision_model': 'point' if self.point_model else 'rectangle',
                'collision_half_extents': [half_length, half_width],
                'approach_observe_ms': round(self.approach_observe_ms, 3),
                'approach_pose_matched':self.approach_pose_matched,
                'approach_height_points':self.approach_height_points,
                'stop_reason': reason, 'stop_pulses': self.stop_pulses,
                'input_moving': input_moving, 'step_ms': round(step_ms, 3),
                'max_step_ms': round(self.max_step_ms, 3),
                'input': [self.command.linear.x, self.command.angular.z],
                'output': [output.linear.x, output.angular.z]})))
        # Normal commands stay on the 50 Hz clock. Publish additional packets
        # only for a safety reduction, rather than duplicating every scan and
        # incoming command onto the reliable Unitree RPC queue.
        reduction = any(abs(new) < abs(old)-1.e-6
                        for new, old in zip(command, self.last_sent_command))
        if not event_driven or reduction:
            self.output.publish(output)
            self.away_scan = bool(away_turn and transition_allowed and command[0] > 0.)
            self.straight_scan = bool(straighten and transition_allowed and command[0] > 0.)
            self.last_sent_command = command
            self.recovery.commit(command, steady, ramp_armed or final_ratio < 1.)
            if (self.front_observed and valid) or not any(command):
                self.last_observed_command = command
        if stop_pulse:
            # Identify the actual limiting endpoint, even if a nearer return
            # outside this arc would otherwise dominate the diagnostics.
            detail = ''
            if scan_hit and scan_approach < 1.:
                index, contact_time = scan_hit[0]
                x, y = self.obstacle_points[index]
                height = (self.endpoint_heights[index] if self.endpoint_heights is not None
                          else math.nan)
                detail = (' scan_hit_xyh=(%.3f,%.3f,%.3f) contact_s=%.3f '
                          'hit_closing=%.3f pose_matched=%s' %
                          (x, y, height, contact_time, self.approach.rates[index],
                           self.approach_pose_matched))
            self.get_logger().info(
                'Motion stop #%d: %s scan=%.6f plan=(%.3f,%.3f) plan_age=%.3f '
                'input=(%.3f,%.3f) measured=(%.3f,%.3f) scan_scale=%.3f memory_scale=%.3f '
                'brake=%.3f native=%.3f recovery=%.3f rear_observed=%s' %
                (self.stop_pulses, reason, self.scan_stamp, plan.linear.x, plan.angular.z,
                 steady-self.planned_received, self.command.linear.x, self.command.angular.z,
                 self.ego_velocity[0], self.ego_velocity[2], scan_approach, memory_scale,
                 braking, unitree_scale, final_ratio, self.rear_observed) + detail)


def main():
    acquire_process_lock('scan_gate')
    # Keep context alive until the executor and subscriptions are destroyed.
    # Async SIGINT context shutdown can race take_message in Humble.
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = ScanSafetyGate()
    try:
        spin_with_signals(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
