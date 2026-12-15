#!/usr/bin/env python3
"""Persistent environment reference map, corrected-keyframe terrain, and export."""

import collections
from concurrent.futures import ThreadPoolExecutor
from array import array
import datetime
import json
import os
import time
from pathlib import Path

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import OccupancyGrid, Path as NavPath, Odometry
from rclpy.node import Node
from rclpy.signals import SignalHandlerOptions
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import PointCloud2, PointField
from std_msgs.msg import Bool, Header
from std_srvs.srv import Trigger
from tf2_ros import Buffer, TransformListener
import yaml
from go2_navigation.driving_cloud import reference_display_samples
from go2_navigation.runtime_guard import spin_with_signals

from environment_grid import (ReferenceTileCache, build_layers, cleared_point_mask, reference_floor_echoes,
                              pose_matrix, transform_points, voxel_filter, reference_self_keep)
from reference_clearance import ReferenceRayCleaner


def stamp_ns(stamp):
    return stamp.sec * 1000000000 + stamp.nanosec


def pose_array(pose):
    p, q = pose.position, pose.orientation
    return (p.x, p.y, p.z, q.x, q.y, q.z, q.w)


def xyz_from_cloud(cloud):
    fields = {f.name: f for f in cloud.fields}
    if not all(name in fields and fields[name].datatype == PointField.FLOAT32
               for name in ('x', 'y', 'z')) or cloud.point_step < 12:
        raise ValueError('Mapping requires float32 XYZ fields')
    if len(cloud.data) < cloud.row_step * cloud.height:
        raise ValueError('Truncated mapping cloud')
    endian = '>' if cloud.is_bigendian else '<'
    dtype = np.dtype(dict(
        names=['x', 'y', 'z'], formats=[endian+'f4']*3,
        offsets=[fields[name].offset for name in ('x', 'y', 'z')],
        itemsize=cloud.point_step))
    data = np.ndarray((cloud.height, cloud.width), dtype=dtype,
                      buffer=cloud.data, strides=(cloud.row_step, cloud.point_step))
    points = np.column_stack([data[name].ravel() for name in ('x', 'y', 'z')])
    return points[np.isfinite(points).all(axis=1)]


def cloud_message(points, stamp, frame, values=None, value_field='intensity', display_sizes=None):
    result = PointCloud2()
    result.header.stamp, result.header.frame_id = stamp, frame
    result.height, result.width = 1, len(points)
    names = ['x', 'y', 'z'] if values is None else ['x', 'y', 'z', value_field]
    if display_sizes is not None:names.append('display_size')
    result.fields = [PointField(name=name, offset=i*4, datatype=PointField.FLOAT32, count=1)
                     for i, name in enumerate(names)]
    coordinates = points if values is None else np.column_stack([points, values])
    if display_sizes is not None:coordinates=np.column_stack([coordinates,display_sizes])
    result.point_step = 4 * len(names)
    result.row_step = result.point_step * len(points)
    result.is_dense = True
    # Generated ROS setters otherwise validate every byte in Python. The
    # typed array takes the fast path with exactly the same PointCloud2 layout.
    result.data = array('B', np.asarray(coordinates, dtype='<f4').tobytes())
    return result


class EnvironmentMapper(Node):
    def __init__(self):
        super().__init__('environment_mapper')

        def param(name, value):
            return self.declare_parameter(name, value).value
        self.frame = param('map_frame', 'map')
        self.odom_frame = param('odom_frame', 'odom_lio')
        self.sensor_frame = param('sensor_frame', 'livox_frame')
        self.reference_self_filter=bool(param('reference_self_filter',False))
        self.reference_structure_confirmation=bool(param('reference_structure_confirmation',False))
        self.reference_near_radius=float(param('reference_near_radius',1.0))
        self.reference_view_baseline=float(param('reference_view_baseline',.20))
        if not all(np.isfinite(v) and v>0. for v in
                   (self.reference_near_radius,self.reference_view_baseline)):
            raise ValueError('Reference viewing radius and baseline must be finite and positive')
        self.self_filter_frame=param('self_filter_frame','base_link_3d')
        self.self_filter_front_x=float(param('self_filter_front_x',.19))
        if not np.isfinite(self.self_filter_front_x) or not 0.<=self.self_filter_front_x<=.38:
            raise ValueError('Reference body mask must match the protected Go2 body [0, .38]')
        self.resolution = float(param('resolution', 0.10))
        self.leaf = float(param('keyframe_voxel_size', 0.05))
        self.flat_ground_tolerance = float(param('flat_ground_tolerance', 0.05))
        self.overlapping_floor_tolerance = float(param('overlapping_floor_tolerance', 0.08))
        self.max_range = float(param('mapping_range', 6.0))
        self.min_z = float(param('min_sensor_height', -1.40))
        self.max_z = float(param('max_sensor_height', 1.50))
        self.max_keyframes = int(param('max_keyframes', 400))
        self.max_extent = float(param('max_map_extent', 60.0))
        self.min_points = int(param('min_points_per_cell', 2))
        self.rate = float(param('update_rate', 1.0))
        self.cloud_rate = float(param('cloud_publish_rate', 1.0))
        self.refresh_period = float(param('keyframe_refresh_period', .5))
        self.refresh_window = float(param('keyframe_refresh_window', .60))
        if not (.2 <= self.refresh_period <= 2. and .2 <= self.refresh_window <= 1.):
            raise ValueError('Invalid bounded keyframe refresh interval')
        self.last_refresh = -1.e30
        self.raw_poses = collections.OrderedDict()
        self.anchor_raw_poses = {}
        self.scan_observed = {}
        self.scan_ground = {}
        self.scan_origins = {}
        self.world_origin_cache = {}
        self.view_extrinsics = {}
        self.pending_floor = {}
        self.ground_planes = collections.OrderedDict()
        self.ground_extrinsics = {}
        self.last_cloud_publish = -1.e30
        self.last_structure_publish = -1.e30
        self.max_preview_age = float(param('max_preview_age', 0.8))
        self.use_graph_fallback=bool(param('use_pose_graph_fallback',False))
        self.output_directory = param('output_directory', '')
        self.parent_launch_pid = int(param('parent_launch_pid', 0))
        if min(self.resolution, self.leaf, self.rate, self.max_extent) <= 0:
            raise ValueError('Environment map limits must be positive')
        if any(not np.isfinite(value) or value < 0. for value in
               (self.flat_ground_tolerance, self.overlapping_floor_tolerance)):
            raise ValueError('Ground flattening tolerance must be finite and non-negative')
        self.tf = Buffer()
        self.listener = TransformListener(self.tf, self)
        self.valid = False
        self.body_cache = collections.deque(maxlen=60)
        self.poses = {}
        self.scans = {}
        self.preview = None
        self.fallback = None
        self.fallback_pending = None
        self.last_layers = None
        self.last_surface_layers = None
        self.grid_bounds = None
        self.last_cloud = None
        self.last_geometry = None
        self.last_status = None
        self.pose_revision = 0
        self.history_revision = -1
        self.published_structure_revision = -1
        self.history_points = np.empty((0, 3), dtype=np.float32)
        self.history_heights = np.empty(0, dtype=np.float32)
        self.history_tiles = ReferenceTileCache(
            self.leaf, self.flat_ground_tolerance, self.overlapping_floor_tolerance,
            near_radius=self.reference_near_radius,view_baseline=self.reference_view_baseline)
        self.reference_executor=ThreadPoolExecutor(max_workers=1,thread_name_prefix='reference-map')
        self.display_executor=ThreadPoolExecutor(max_workers=1,thread_name_prefix='reference-display')
        self.clear_executor=ThreadPoolExecutor(max_workers=1,thread_name_prefix='reference-clear')
        self.reference_future=None
        self.ray_cleaner=ReferenceRayCleaner()
        self.clear_future=None
        self.latest_clear_rays=None
        self.last_clear_stamp=-1
        self.display_future=None
        self.display_future_revision=-1
        self.reference_future_revision=-1
        self.world_cache={}
        self.pending_clears=collections.deque(maxlen=64)
        self.last_build_key=None
        latched = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                             durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.environment_pub = self.create_publisher(
            PointCloud2, '/mapping/environment_cloud', latched)
        self.structure_pub = self.create_publisher(
            PointCloud2, '/mapping/historical_structure', latched)
        self.surface_pub = self.create_publisher(PointCloud2, '/mapping/terrain_surface', latched)
        self.map_pub = self.create_publisher(OccupancyGrid, '/mapping/environment_map', latched)
        # A reference rebuild used to block subscription callbacks for up to
        # half a second. Preserve the time-paired inputs across that work;
        # stamps and the existing freshness checks remain unchanged.
        input_qos=QoSProfile(depth=30,reliability=ReliabilityPolicy.BEST_EFFORT)
        self.create_subscription(PointCloud2, '/cloud_registered_body', self.on_body,input_qos)
        self.create_subscription(PointCloud2, '/cloud_registered', self.on_preview,
                                 qos_profile_sensor_data)
        self.create_subscription(Odometry, '/Odometry_validated', self.on_raw_pose,64)
        self.create_subscription(PoseStamped,'/perception/deskewed_ground_plane',self.on_ground,64)
        self.create_subscription(NavPath, '/loop_closure/corrected_path', self.on_path, latched)
        if self.use_graph_fallback:
            self.create_subscription(
                PointCloud2, '/loop_closure/global_map', self.on_fallback, latched)
        self.create_subscription(Bool, '/lio/localization_valid', self.on_valid, latched)
        self.create_subscription(PointCloud2,'/safety/cleared_obstacle_volumes',
                                 self.on_clear_volumes,10)
        self.create_subscription(PointCloud2,'/unitree/near_clearance_segments',
                                 self.on_reference_rays,qos_profile_sensor_data)
        self.create_service(Trigger, '/mapping/save', self.save)
        self.create_timer(1.0 / self.rate, self.publish_map)
        # Harvest completed work promptly without rebuilding geometry at 20 Hz.
        self.create_timer(.05, self.flush_reference_display)
        self.get_logger().info('Persistent environment mapping ready: %.2f m/cell, %.1f Hz; '
                               'reference layers do not overwrite live Nav2 safety maps' %
                               (self.resolution, self.rate))

    def on_valid(self, message):
        self.valid = message.data
        if not self.valid:
            self.preview = None
            self.body_cache.clear()
            # Keep the last environment for orientation, but stop integrating
            # until LIO recovers. The base motion gate remains in charge.

    def on_body(self, message):
        if self.valid:
            self.body_cache.append((stamp_ns(message.header.stamp), message))

    def on_preview(self, message):
        if self.valid:
            self.preview = message

    def on_raw_pose(self, message):
        values = pose_array(message.pose.pose)
        if not np.isfinite(values).all():
            return
        key = stamp_ns(message.header.stamp)
        self.raw_poses[key] = values
        while len(self.raw_poses) > 128:
            self.raw_poses.popitem(last=False)

    def on_ground(self, message):
        self.ground_planes[stamp_ns(message.header.stamp)] = message
        while len(self.ground_planes)>128:self.ground_planes.popitem(last=False)

    def measured_heights(self,points,stamp,frame):
        plane = self.ground_planes.get(stamp)
        if plane is None:return None
        key = (plane.header.frame_id,frame)
        if key not in self.ground_extrinsics:
            try:
                tf = self.tf.lookup_transform(*key,rclpy.time.Time())
                p,q = tf.transform.translation,tf.transform.rotation
                self.ground_extrinsics[key] = pose_matrix((p.x,p.y,p.z,q.x,q.y,q.z,q.w))
            except Exception:return None
        body = transform_points(points,self.ground_extrinsics[key])
        p,q = plane.pose.position,plane.pose.orientation
        values = (p.x,p.y,p.z,q.x,q.y,q.z,q.w)
        if not np.isfinite(values).all() or abs(q.x*q.x+q.y*q.y+q.z*q.z+q.w*q.w-1.)>.001:
            return None
        normal = np.array([2*(q.x*q.z+q.y*q.w),2*(q.y*q.z-q.x*q.w),1-2*(q.x*q.x+q.y*q.y)])
        heights = (body-[p.x,p.y,p.z])@normal
        return heights

    def measured_floor(self,points,stamp,frame):
        heights=EnvironmentMapper.measured_heights(self,points,stamp,frame)
        return None if heights is None else np.isfinite(heights)&(np.abs(heights)<=self.flat_ground_tolerance)

    def reference_echo_mask(self, points, heights, floor, frame):
        if frame != 'unitree_lidar_aligned' or not self.reference_structure_confirmation:
            return np.zeros(len(points), dtype=bool)
        return reference_floor_echoes(points, heights, floor, self.overlapping_floor_tolerance)

    def reference_input(self,points,stamp,frame):
        heights=self.measured_heights(points,stamp,frame)
        floor=None if heights is None else np.isfinite(heights)&(np.abs(heights)<=self.flat_ground_tolerance)
        if heights is not None and frame == 'unitree_lidar_aligned':
            keep = ~EnvironmentMapper.reference_echo_mask(self, points, heights, floor, frame)
            points, heights, floor = points[keep], heights[keep], floor[keep]
        if not self.reference_self_filter:return points,floor
        key=(self.self_filter_frame,frame)
        if key not in self.ground_extrinsics:
            try:
                tf=self.tf.lookup_transform(*key,rclpy.time.Time())
                p,q=tf.transform.translation,tf.transform.rotation
                self.ground_extrinsics[key]=pose_matrix((p.x,p.y,p.z,q.x,q.y,q.z,q.w))
            except Exception:
                # An unknown mounting transform cannot justify discarding XYZ.
                return points,floor
        body=transform_points(points,self.ground_extrinsics[key])
        keep=reference_self_keep(body,heights,self.self_filter_front_x,self.flat_ground_tolerance)
        return points[keep],None if floor is None else floor[keep]

    def complete_pending_floor(self):
        # Ground fitting may finish after a keyframe has already been frozen.
        # Keep bounded selected raw endpoints so the exact matching plane can
        # still classify them. Missing planes remain unknown; no guessed floor.
        now=self.get_clock().now().nanoseconds
        for anchor,entries in list(self.pending_floor.items()):
            remaining=[]
            discard=[]
            for stamp,frame,raw,indices in entries:
                if now-stamp>2_000_000_000:continue
                flags=self.measured_floor(raw,stamp,frame)
                if flags is None:
                    remaining.append((stamp,frame,raw,indices));continue
                if frame == 'unitree_lidar_aligned':
                    heights = self.measured_heights(raw, stamp, frame)
                    echo = self.reference_echo_mask(raw, heights, flags, frame)
                    if echo.any():
                        discard.append(indices[echo])
                current=self.scan_ground[anchor].copy()
                current[indices]=flags
                self.scan_ground[anchor]=current
                self.pose_revision+=1
            if remaining:self.pending_floor[anchor]=remaining
            else:self.pending_floor.pop(anchor,None)
            if discard:
                remove = np.zeros(len(self.scans[anchor]), dtype=bool)
                remove[np.concatenate(discard)] = True
                self.remove_reference_points(anchor, remove)

    def viewing_origin(self,frame):
        """Actual body centre in the acquisition sensor frame, never the anchor.

        The LiDAR's offset traces an arc during a stationary body turn. Using
        the sensor or keyframe position would mistake that arc for translated
        corroboration. Unknown mounting provenance must retain geometry.
        """
        if not self.reference_structure_confirmation:return np.full(3,np.nan,dtype=np.float32)
        if frame not in self.view_extrinsics:
            try:
                tf=self.tf.lookup_transform(frame,self.self_filter_frame,rclpy.time.Time())
                p=tf.transform.translation
                origin=np.array([p.x,p.y,p.z],dtype=np.float32)
                if not np.isfinite(origin).all():return np.full(3,np.nan,dtype=np.float32)
                self.view_extrinsics[frame]=origin
            except Exception:return np.full(3,np.nan,dtype=np.float32)
        return self.view_extrinsics[frame]

    def refresh_keyframe(self):
        """Replace the active keyframe with recent scans, including at rest.

        This is a bounded observation window in the existing graph anchor;
        it creates no new optimizer variables. Frozen keyframes retain their
        individually corrected poses and evidence-based clearing.
        """
        if not self.poses or not self.body_cache:
            return
        anchor = max(self.poses)
        newest = self.body_cache[-1][0]
        seconds = newest / 1.e9
        age = self.get_clock().now().nanoseconds / 1.e9 - seconds
        if not -.05 <= age <= .35 or seconds-self.last_refresh < self.refresh_period:
            return
        if anchor not in self.anchor_raw_poses:
            if anchor in self.raw_poses:
                self.anchor_raw_poses[anchor] = pose_matrix(self.raw_poses[anchor])
            else:
                # A mapper may start after the graph's last keyframe. Its
                # corrected anchor and the current map correction recover the
                # same raw anchor; this reference transform never drives motion.
                correction = self.tf.lookup_transform(self.frame, self.odom_frame, rclpy.time.Time())
                p,q = correction.transform.translation, correction.transform.rotation
                map_from_odom = pose_matrix((p.x,p.y,p.z,q.x,q.y,q.z,q.w))
                self.anchor_raw_poses[anchor] = np.linalg.inv(map_from_odom) @ pose_matrix(self.poses[anchor])
        anchor_inverse = np.linalg.inv(self.anchor_raw_poses[anchor])
        parts = []
        floor_parts = []
        origin_parts = []
        missing = []
        offset = 0
        observed = None
        for key, cloud in self.body_cache:
            if key < anchor or newest-key > self.refresh_window*1.e9 or key not in self.raw_poses:
                continue
            points = xyz_from_cloud(cloud)
            distance = np.sum(points[:,:2]**2,axis=1)
            points = points[(distance <= self.max_range**2) &
                            (points[:,2] >= self.min_z) & (points[:,2] <= self.max_z)]
            points,floor=self.reference_input(points,key,cloud.header.frame_id)
            relative = anchor_inverse @ pose_matrix(self.raw_poses[key])
            parts.append(transform_points(points,relative))
            origin=self.viewing_origin(cloud.header.frame_id)
            origin=relative[:3,:3]@origin+relative[:3,3]
            origin_parts.append(np.broadcast_to(origin,(len(points),3)))
            floor_parts.append(np.zeros(len(points),dtype=bool) if floor is None else floor)
            if floor is None:missing.append((key,cloud.header.frame_id,points,offset))
            offset+=len(points)
            observed = key
        if not parts:
            return
        flags=np.concatenate(floor_parts)
        self.scans[anchor],selected = voxel_filter(np.concatenate(parts),self.leaf,True,flags)
        self.scan_ground[anchor] = flags[selected]
        self.scan_origins[anchor]=np.concatenate(origin_parts).astype(np.float32)[selected]
        self.world_origin_cache.pop(anchor,None)
        self.pending_floor.pop(anchor,None)
        for key,frame,raw,offset in missing:
            indices=np.flatnonzero((selected>=offset)&(selected<offset+len(raw)))
            if len(indices):self.pending_floor.setdefault(anchor,[]).append(
                (key,frame,raw[selected[indices]-offset],indices))
        self.scan_observed[anchor] = observed
        self.world_cache.pop(anchor,None)
        self.pose_revision += 1
        self.last_refresh = seconds

    def on_path(self, message):
        if message.header.frame_id != self.frame:
            self.get_logger().error('Corrected path has unexpected frame')
            return
        poses = {stamp_ns(p.header.stamp): pose_array(p.pose)
                 for p in message.poses[-self.max_keyframes:]}
        if poses != self.poses:
            self.poses = poses
            self.scans = {k: v for k, v in self.scans.items() if k in poses}
            self.world_cache = {k:v for k,v in self.world_cache.items() if k in poses}
            self.anchor_raw_poses = {k:v for k,v in self.anchor_raw_poses.items() if k in poses}
            self.scan_observed = {k:v for k,v in self.scan_observed.items() if k in poses}
            self.scan_ground = {k:v for k,v in self.scan_ground.items() if k in poses}
            self.scan_origins = {k:v for k,v in self.scan_origins.items() if k in poses}
            self.world_origin_cache = {k:v for k,v in self.world_origin_cache.items() if k in poses}
            self.pending_floor = {k:v for k,v in self.pending_floor.items() if k in poses}
            self.pose_revision += 1

    def on_fallback(self, message):
        if message.header.frame_id == self.frame:
            self.fallback_pending = message

    def on_reference_rays(self,message):
        self.latest_clear_rays=message

    def clear_reference_from_rays(self):
        if self.clear_future is not None and self.clear_future.done():
            future, self.clear_future = self.clear_future, None
            try:
                volumes=future.result()
                # A loop correction during the job changes the map frame.
                unchanged=all(self.poses.get(key)==pose for key,pose in self.clear_graph.items())
                if unchanged and len(volumes):
                    self.pending_clears.append((self.clear_header,volumes))
                elif not unchanged:
                    self.ray_cleaner.pending.clear()
            except Exception as error:
                self.get_logger().error('Reference ray clearing failed: '+str(error),
                                        throttle_duration_sec=5.)
        message=self.latest_clear_rays
        if self.clear_future is not None or message is None or not len(self.history_points):return
        stamp=stamp_ns(message.header.stamp)
        age=(self.get_clock().now().nanoseconds-stamp)/1.e9
        if stamp<=self.last_clear_stamp or not -.05<=age<=.35:return
        if stamp not in self.raw_poses or stamp not in self.ground_planes:return
        ground=self.ground_planes[stamp]
        names=('x','y','z','origin_x','origin_y','origin_z')
        fields={f.name:f for f in message.fields}
        if (message.height!=1 or not message.width or
            any(k not in fields or fields[k].datatype!=7 or fields[k].count!=1 or
                fields[k].offset+4>message.point_step for k in names) or
            len(message.data)<message.width*message.point_step):return
        try:
            def matrix(target,source):
                t=self.tf.lookup_transform(target,source,rclpy.time.Time()).transform
                p,q=t.translation,t.rotation
                return pose_matrix((p.x,p.y,p.z,q.x,q.y,q.z,q.w))
            map_from_sensor=matrix(self.frame,self.odom_frame)@pose_matrix(self.raw_poses[stamp])
            map_from_body=map_from_sensor@matrix(message.header.frame_id,ground.header.frame_id)
            g=pose_matrix(pose_array(ground.pose))
            normal=map_from_body[:3,:3]@g[:3,2]
            floor=transform_points(g[:3,3][None,:],map_from_body)[0]
            plane=np.r_[normal,-normal@floor]
        except Exception:return
        dtype=np.dtype({'names':names,'formats':['>f4' if message.is_bigendian else '<f4']*6,
                        'offsets':[fields[k].offset for k in names],'itemsize':message.point_step})
        data=np.frombuffer(message.data,dtype=dtype,count=message.width)
        ends=transform_points(np.column_stack([data[k] for k in names[:3]]),map_from_sensor)
        origins=transform_points(np.column_stack([data[k] for k in names[3:]]),map_from_sensor)
        self.last_clear_stamp=stamp
        self.clear_header=Header(stamp=message.header.stamp,frame_id=self.frame)
        self.clear_graph=dict(self.poses)
        self.clear_future=self.clear_executor.submit(self.ray_cleaner.update,
            self.history_points,self.history_heights,ends,origins,plane,
            map_from_body[:3,3],stamp/1.e9)

    def on_clear_volumes(self,message):
        names=('x','y','z_min','z_max','radius')
        fields={f.name:f for f in message.fields}
        if (message.height!=1 or not message.width or
                not all(k in fields and fields[k].datatype==7 for k in names)
                or len(message.data)<message.width*message.point_step):return
        dtype=np.dtype({'names':names,'formats':['>f4' if message.is_bigendian else '<f4']*5,
                        'offsets':[fields[k].offset for k in names],'itemsize':message.point_step})
        data=np.frombuffer(message.data,dtype=dtype,count=message.width)
        volumes=np.column_stack([data[k] for k in names])
        if (not np.isfinite(volumes).all() or (volumes[:,4]<=0).any() or
                (volumes[:,3]<volumes[:,2]).any()):return
        self.pending_clears.append((message.header,volumes))

    def world_scan(self,stamp):
        scan,pose=self.scans[stamp],self.poses[stamp]
        cached=self.world_cache.get(stamp)
        if cached is None or cached[0]!=pose or cached[1] is not scan:
            points=transform_points(scan,pose_matrix(pose))
            cached=(pose,scan,points)
            self.world_cache[stamp]=cached
        return cached[2]

    def remove_reference_points(self, stamp, remove):
        """Keep provenance and any outstanding late plane indices aligned."""
        self.scans[stamp]=self.scans[stamp][~remove]
        if stamp in self.scan_ground:self.scan_ground[stamp]=self.scan_ground[stamp][~remove]
        if stamp in self.scan_origins:
            self.scan_origins[stamp]=self.scan_origins[stamp][~remove]
        self.world_origin_cache.pop(stamp,None)
        if stamp in self.pending_floor:
            new_indices=np.cumsum(~remove)-1
            self.pending_floor[stamp]=[(s,f,p[~remove[i]],new_indices[i[~remove[i]]])
                for s,f,p,i in self.pending_floor[stamp]]
        self.world_cache.pop(stamp,None)

    def apply_clear_volumes(self):
        # Batch confirmed clears so each keyframe is transformed and indexed
        # once per evidence frame, even when several jobs finish in one tick.
        batches = collections.defaultdict(list)
        for _ in range(len(self.pending_clears)):
            header, volumes = self.pending_clears.popleft()
            batches[header.frame_id].append((header, volumes))
        changed=False
        for frame, batch in batches.items():
            try:
                tf=self.tf.lookup_transform(frame,self.frame,rclpy.time.Time())
            except Exception:
                self.pending_clears.extend(batch)
                continue
            t,q=tf.transform.translation,tf.transform.rotation
            frame_from_map=pose_matrix((t.x,t.y,t.z,q.x,q.y,q.z,q.w))
            stamps = np.repeat([stamp_ns(header.stamp) for header, _ in batch],
                               [len(volumes) for _, volumes in batch])
            volumes = np.concatenate([volumes for _, volumes in batch])
            latest = stamps.max()
            lower = (volumes[:, :2] - volumes[:, 4, None]).min(axis=0)
            upper = (volumes[:, :2] + volumes[:, 4, None]).max(axis=0)
            for stamp in list(self.scans):
                # A later observation is allowed to put a real object back.
                observed = self.scan_observed.get(stamp,stamp)
                if observed>latest or stamp not in self.poses:continue
                world=self.world_scan(stamp)
                if not len(world):continue
                points=transform_points(world,frame_from_map)
                # Reject far keyframes before allocating a spatial index.
                if (np.any(points[:,:2].max(axis=0)<lower) or
                        np.any(points[:,:2].min(axis=0)>upper)):continue
                remove=cleared_point_mask(points,volumes[stamps >= observed])
                if stamp in self.scan_ground:
                    remove &= ~self.scan_ground[stamp]
                if remove.any():
                    EnvironmentMapper.remove_reference_points(self, stamp, remove)
                    changed=True
            if self.fallback is not None and len(self.fallback):
                remove=cleared_point_mask(transform_points(self.fallback,frame_from_map),volumes)
                if remove.any():self.fallback=self.fallback[~remove];changed=True
        if changed:self.pose_revision+=1

    def reconcile_keyframes(self):
        if not self.body_cache:
            return
        oldest = self.body_cache[0][0] - 50000000
        for stamp in self.poses:
            if stamp in self.scans or stamp < oldest:
                continue
            closest, cloud = min(self.body_cache, key=lambda entry: abs(entry[0] - stamp))
            difference = abs(closest - stamp)
            if difference > 50000000:
                continue
            points = xyz_from_cloud(cloud)
            radius = np.linalg.norm(points, axis=1)
            points = points[(radius > 0.25) & (radius < self.max_range) &
                            (points[:, 2] >= self.min_z) & (points[:, 2] <= self.max_z)]
            points,floor=self.reference_input(points,closest,cloud.header.frame_id)
            self.scans[stamp],selected = voxel_filter(points, self.leaf,True,floor)
            if floor is not None:floor=floor[selected]
            self.scan_ground[stamp]=np.zeros(len(self.scans[stamp]),dtype=bool) if floor is None else floor
            # A nearby timestamp was historically accepted for coarse seeding.
            # Without the exact acquisition pose it cannot establish a body
            # viewing origin in this anchor. The later dense refresh replaces
            # it with time-paired provenance; unknown origins retain geometry.
            origin=self.viewing_origin(cloud.header.frame_id) if closest==stamp else np.full(3,np.nan)
            self.scan_origins[stamp]=np.broadcast_to(origin,(len(self.scans[stamp]),3)).copy()
            if floor is None:self.pending_floor[stamp]=[(closest,cloud.header.frame_id,
                self.scans[stamp],np.arange(len(self.scans[stamp])))]
            self.pose_revision += 1

    def historical_cloud(self):
        EnvironmentMapper.collect_reference_result(self)
        if self.history_revision == self.pose_revision:
            return self.history_points
        if self.reference_future is not None:
            return self.history_points
        return EnvironmentMapper.start_reference_rebuild(self)

    def collect_reference_result(self):
        if self.reference_future is not None and self.reference_future.done():
            future=self.reference_future
            self.reference_future=None
            try:
                self.history_points,self.history_heights=future.result()
                self.history_revision=self.reference_future_revision
            except Exception as error:
                self.get_logger().error('Reference rebuild failed: '+str(error),throttle_duration_sec=5.)

    def start_reference_rebuild(self):
        self.world_cache={k:v for k,v in self.world_cache.items() if k in self.scans}
        observations = {stamp: self.world_scan(stamp) for stamp in self.poses if stamp in self.scans}
        if self.fallback is not None and len(self.scans) < len(self.poses):
            # A late-starting mapper cannot recover past dense body scans.
            # Use the already-corrected coarse graph cloud for that old area.
            observations['fallback'] = self.fallback
        # Arrays handed to this worker are immutable snapshots: every refresh,
        # late label and confirmed clear replaces its old array. The worker
        # owns the tile cache; only this ROS thread accepts completed results.
        # One in-flight job bounds memory and preserves result ordering.
        self.reference_future_revision=self.pose_revision
        args=(observations,dict(self.scan_ground))
        if getattr(self,'reference_structure_confirmation',False):
            observers={}
            for stamp in self.poses:
                if stamp not in self.scans or stamp not in self.scan_origins:continue
                origin,pose=self.scan_origins[stamp],self.poses[stamp]
                cached=self.world_origin_cache.get(stamp)
                if cached is None or cached[0]!=pose or cached[1] is not origin:
                    world=transform_points(origin,pose_matrix(pose))[:,:2]
                    cached=(pose,origin,world)
                    self.world_origin_cache[stamp]=cached
                observers[stamp]=cached[2]
            args+= (observers,)
        self.reference_future=self.reference_executor.submit(self.history_tiles.update,*args)
        return self.history_points

    def flush_reference_display(self):
        if not self.valid:return
        EnvironmentMapper.collect_reference_result(self)
        EnvironmentMapper.publish_structure_async(
            self,self.history_points,self.get_clock().now().nanoseconds/1.e9)

    def destroy_node(self):
        # No ROS entities are accessed by the worker. Drain it before freeing
        # the owning node, including normal signal-driven shutdown.
        executor=getattr(self,'reference_executor',None)
        if executor is not None:executor.shutdown(wait=True,cancel_futures=True)
        executor=getattr(self,'display_executor',None)
        if executor is not None:executor.shutdown(wait=True,cancel_futures=True)
        executor=getattr(self,'clear_executor',None)
        if executor is not None:executor.shutdown(wait=True,cancel_futures=True)
        return super().destroy_node()

    def publish_structure_async(self, points, seconds):
        if self.display_future is not None and self.display_future.done():
            future=self.display_future;self.display_future=None
            try:
                display_points,display_heights,display_sizes=future.result()
                self.structure_pub.publish(cloud_message(
                    display_points,self.get_clock().now().to_msg(),self.frame,
                    display_heights,'height_above_ground',display_sizes))
                self.published_structure_revision=self.display_future_revision
            except Exception as error:
                self.get_logger().warning('Reference display failed: '+str(error),
                                          throttle_duration_sec=5.)
        if (self.display_future is not None or not self.structure_pub.get_subscription_count() or
                self.published_structure_revision==self.history_revision or
                seconds-self.last_structure_publish<1./max(.1,self.cloud_rate)):
            return
        center=self.poses[max(self.poses)][:2] if self.poses else (0.,0.)
        try:
            robot=self.tf.lookup_transform(self.frame,'base_link',rclpy.time.Time())
            center=(robot.transform.translation.x,robot.transform.translation.y)
        except Exception:pass
        # One bounded display job, independent of the next history rebuild.
        # Both consume immutable snapshots, never a mutable ROS node.
        self.display_future_revision=self.history_revision
        # Rate-limit starts, not deliveries: a completed background job must
        # not add a second full publication interval to the refresh latency.
        self.last_structure_publish=seconds
        self.display_future=self.display_executor.submit(
            reference_display_samples,points,self.history_heights,center,16000,
            self.reference_structure_confirmation)

    def publish_map(self):
        if self.parent_launch_pid:
            try:
                argv = Path('/proc/%d/cmdline' % self.parent_launch_pid).read_bytes()
                parent_alive = b'go2_lio_navigation.launch.py' in argv
            except OSError:
                parent_alive = False
            if not parent_alive:
                self.get_logger().info(
                    'Parent navigation launch stopped; closing environment view')
                rclpy.shutdown()
                return
        if not self.valid:
            return
        started = time.perf_counter()
        try:
            self.reconcile_keyframes()
            self.complete_pending_floor()
            self.refresh_keyframe()
            if self.fallback_pending is not None:
                self.fallback = xyz_from_cloud(self.fallback_pending)
                self.fallback_pending = None
                self.pose_revision += 1
            self.apply_clear_volumes()
            points = self.historical_cloud()
            self.clear_reference_from_rays()
            seconds = self.get_clock().now().nanoseconds / 1.e9
            self.publish_structure_async(points, seconds)
            # The driving page only needs measured 3-D history. Building a
            # full elevation raster with no consumer wastes the sensor callback
            # budget; save() can build it from the latest snapshot on demand.
            if not any(p.get_subscription_count() for p in
                       (self.map_pub, self.surface_pub, self.environment_pub)):
                return
            preview_key=None
            # A current scan already has a separate live obstacle display and
            # terrain lane. Once dense history exists it must not trigger a
            # complete reference raster rebuild on every timer tick.
            if not len(points) and self.preview is not None:
                age = (self.get_clock().now().nanoseconds -
                       stamp_ns(self.preview.header.stamp)) / 1.e9
                if -.05 <= age < self.max_preview_age:
                    transform = self.tf.lookup_transform(
                        self.frame, self.odom_frame, rclpy.time.Time())
                    t, q = transform.transform.translation, transform.transform.rotation
                    matrix = pose_matrix((t.x, t.y, t.z, q.x, q.y, q.z, q.w))
                    preview_key=(stamp_ns(self.preview.header.stamp),tuple(matrix.ravel()))
                    preview = xyz_from_cloud(self.preview)
                    # Bound preview radius around the sensor, not map origin.
                    sensor = self.tf.lookup_transform(
                        self.odom_frame, self.sensor_frame, rclpy.time.Time())
                    p = sensor.transform.translation
                    delta = preview - np.array([p.x, p.y, p.z])
                    preview = preview[(np.linalg.norm(delta, axis=1) < self.max_range) &
                                      (delta[:, 2] >= self.min_z) & (delta[:, 2] <= self.max_z)]
                    points = np.concatenate([points, transform_points(preview, matrix)])
            # Inputs may advance while a background job is still running.
            # Rasterize the completed geometry revision, never mark an older
            # result as if it already represented those newer inputs.
            build_key=(self.history_revision,preview_key)
            if build_key==self.last_build_key:
                # Keep latched outputs; do not sort/rasterize old geometry on
                # timer retries. A newly attached subscriber receives it too.
                if self.last_layers is not None:
                    self.publish_reference_clouds(self.last_geometry,self.last_layers)
                return
            # Classification uses dense keyframe observations; downsampling
            # the result first would erase the vertical extent of thin walls.
            layers = build_layers(points, self.resolution, self.min_points, self.max_extent,
                                  previous_bounds=self.grid_bounds)
            if layers is None:
                return
            self.grid_bounds = np.concatenate([
                layers['origin'], layers['origin'] + self.resolution *
                np.array([layers['width'], layers['height']])])
            current = self.get_clock().now()
            stamp = current.to_msg()
            self.publish_reference_clouds(points,layers)
            grid = OccupancyGrid()
            grid.header.stamp, grid.header.frame_id = stamp, self.frame
            grid.info.map_load_time = stamp
            grid.info.resolution = self.resolution
            grid.info.width, grid.info.height = layers['width'], layers['height']
            grid.info.origin.position.x = float(layers['origin'][0])
            grid.info.origin.position.y = float(layers['origin'][1])
            # This plane is only a reference overlay, below measured terrain.
            # Grey unknown cells must not look like black occupied cells or
            # be fabricated into free terrain where HAP has no floor return.
            if len(layers['surface']):
                grid.info.origin.position.z = (
                    float(np.percentile(layers['surface'][:, 2], 5)) - 0.04)
            grid.info.origin.orientation.w = 1.0
            grid.data = array('b', layers['costs'].ravel().tobytes())
            self.map_pub.publish(grid)
            self.last_layers, self.last_geometry = layers, points
            self.last_build_key=build_key
            status = (len(self.scans), len(self.poses), grid.info.width, grid.info.height)
            if status != self.last_status:
                self.get_logger().info('Environment map: %d/%d dense keyframes, %dx%d cells, '
                                       '%d terrain cells' % (*status, len(layers['surface'])),
                                       throttle_duration_sec=5.0)
                self.last_status = status
            elapsed = time.perf_counter() - started
            if elapsed > 1. / self.rate:
                self.get_logger().warning(
                    'Reference map took %.0f ms: %d points, %d rebuilt tiles; '
                    'live safety uses its independent observation stream' %
                    (elapsed*1000, len(points), self.history_tiles.last_rebuilt_tiles),
                    throttle_duration_sec=5.0)
        except Exception as error:
            self.get_logger().warning('Environment update skipped: %s' % error,
                                      throttle_duration_sec=5.0)

    def publish_reference_clouds(self,points,layers):
        if self.surface_pub.get_subscription_count() > 0 and self.last_surface_layers is not layers:
            self.surface_pub.publish(cloud_message(layers['surface'], self.get_clock().now().to_msg(),
                                                   self.frame, layers['surface_costs']))
            self.last_surface_layers = layers
        # Late RViz subscriptions need a latched 3-D sample even when geometry
        # has not changed. Cache its voxelization for that whole build revision.
        now=self.get_clock().now();seconds=now.nanoseconds/1.e9
        if seconds-self.last_cloud_publish<1./max(.1,self.cloud_rate):return
        if self.environment_pub.get_subscription_count()>0:
            key=(id(points),id(layers))
            if getattr(self,'cloud_cache_key',None)!=key:
                self.last_cloud=voxel_filter(points,self.resolution)
                self.cloud_cache_key=key
            self.environment_pub.publish(cloud_message(self.last_cloud,now.to_msg(),self.frame))
        self.last_cloud_publish=seconds

    def save(self, request, response):
        try:
            # Export the latest completed metric snapshot, even when the 2-D
            # reference view is not subscribed. Display flattening is never saved.
            if len(self.history_points) and self.last_geometry is not self.history_points:
                self.last_layers=build_layers(self.history_points,self.resolution,self.min_points,
                                              self.max_extent,previous_bounds=self.grid_bounds)
                self.last_geometry=self.history_points
            if self.last_layers is None:
                response.success, response.message = False, 'No valid environment map yet'
                return response
            root = Path(self.output_directory) if self.output_directory else (
                Path(os.environ.get('GO2_HUMBLE_PROJECT_ROOT', os.getcwd())) / 'maps')
            directory = root / datetime.datetime.now().strftime('environment_%Y%m%d_%H%M%S_%f')
            directory.mkdir(parents=True, exist_ok=False)
            layers = self.last_layers
            costs = layers['costs']
            image = np.where(costs < 0, 205, np.where(costs >= 90, 0, 254)).astype(np.uint8)
            with (directory / 'map.pgm').open('wb') as stream:
                stream.write(('P5\n%d %d\n255\n' % (layers['width'], layers['height'])).encode())
                stream.write(np.flipud(image).tobytes())
            origin = [float(x) for x in layers['origin']] + [0.0]
            metadata = dict(image='map.pgm', mode='trinary', resolution=self.resolution,
                            origin=origin, negate=0, occupied_thresh=0.65, free_thresh=0.25)
            (directory / 'map.yaml').write_text(yaml.safe_dump(metadata), encoding='utf-8')
            np.savez_compressed(directory / 'elevation.npz', elevation_m=layers['elevation'],
                                terrain_cost=costs, origin_xy=layers['origin'],
                                resolution=self.resolution)
            cloud = voxel_filter(self.last_geometry, self.resolution)
            header = ('# .PCD v0.7\nVERSION 0.7\nFIELDS x y z\nSIZE 4 4 4\nTYPE F F F\n'
                      'COUNT 1 1 1\nWIDTH %d\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\n'
                      'POINTS %d\nDATA binary\n' % (len(cloud), len(cloud)))
            with (directory / 'environment.pcd').open('wb') as stream:
                stream.write(header.encode())
                stream.write(np.asarray(cloud, dtype='<f4').tobytes())
            info = dict(frame=self.frame, reference_map=True, relocalization_ready=False,
                        dense_keyframes=len(self.scans), graph_keyframes=len(self.poses),
                        clipped=layers['clipped'], elevation_units='metres',
                        note='Exported reference map; validate before saved-map navigation.')
            (directory / 'metadata.json').write_text(json.dumps(info, indent=2), encoding='utf-8')
            response.success, response.message = True, str(directory)
        except Exception as error:
            response.success, response.message = False, str(error)
        return response


def main():
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = EnvironmentMapper()
    try:
        spin_with_signals(node)
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
