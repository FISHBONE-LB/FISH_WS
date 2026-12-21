#!/usr/bin/env python3
"""Publish standalone terrain and driving views for RViz."""
import math
import os
from array import array
from pathlib import Path

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from go2_navigation.driving_cloud import WallHistoryView, live_scan_stamp, RollingLiveVoxels
from rcl_interfaces.msg import SetParametersResult
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import PointCloud2, PointField
from std_msgs.msg import Bool
from tf2_ros import Buffer, TransformException, TransformListener


def coarsen_surface(points, costs, resolution):
    """One XY square per bin, retaining the highest-cost endpoint's height."""
    cells = np.floor(points[:, :2] / resolution).astype(np.int64)
    order = np.lexsort((-costs, cells[:, 1], cells[:, 0]))
    grouped = cells[order]
    starts = np.r_[0, np.flatnonzero(np.any(np.diff(grouped, axis=0), axis=1)) + 1]
    chosen = order[starts]
    result = points[chosen].copy()
    result[:, :2] = (cells[chosen] + .5) * resolution
    return result, costs[chosen]


class EnvironmentTerrainDisplay(Node):
    def __init__(self):
        super().__init__('environment_terrain_display')
        self.declare_parameter('display_resolution', .10)
        self.declare_parameter('enabled', True)
        self.declare_parameter('parent_launch_pid', 0)
        self.add_on_set_parameters_callback(self.validate)
        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                         durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.output = self.create_publisher(PointCloud2, '/visualization/environment_terrain', qos)
        self.localized = False
        self.terrain_subscription = None
        self.create_subscription(Bool, '/lio/localization_valid', self.on_localization_valid, qos)
        self.last_size = None
        self.history_qos = qos
        self.structure = self.create_publisher(
            PointCloud2, '/visualization/standalone_structure_voxels', qos)
        self.structure_lods=[self.create_publisher(PointCloud2,
            '/visualization/standalone_structure_voxels'+suffix,qos) for suffix in ('_medium','_far')]
        self.live = self.create_publisher(PointCloud2, '/visualization/standalone_live_voxels', 1)
        self.driving_subscriptions = []
        self.driving_scan = self.driving_ground = self.previous_structure = None
        self.driving_tf = self.driving_listener = None
        self.live_voxels = RollingLiveVoxels()
        self.wall_history = WallHistoryView()
        self.create_timer(1./15., self.update_driving_view)

    def update_driving_view(self):
        # Do not request an expensive elevation raster while only the 3-D
        # driving view is visible. A late terrain viewer receives latched data.
        if self.output.get_subscription_count() and self.terrain_subscription is None:
            self.terrain_subscription=self.create_subscription(
                PointCloud2,'/mapping/terrain_surface',self.on_cloud,self.history_qos)
        elif not self.output.get_subscription_count() and self.terrain_subscription is not None:
            self.destroy_subscription(self.terrain_subscription)
            self.terrain_subscription=None
        if not (self.structure.get_subscription_count() or self.live.get_subscription_count() or
                any(p.get_subscription_count() for p in self.structure_lods)):
            for subscription in self.driving_subscriptions:
                self.destroy_subscription(subscription)
            self.driving_subscriptions.clear()
            self.driving_scan = self.driving_ground = None
            self.live_voxels.reset()
            if self.wall_history.source is not None:
                self.wall_history = WallHistoryView()
            if self.driving_listener is not None:
                self.driving_listener.unregister()
                self.driving_tf = self.driving_listener = None
            return
        if not self.driving_subscriptions:
            self.driving_tf = Buffer()
            self.driving_listener = TransformListener(self.driving_tf, self)
            self.driving_subscriptions = [
                self.create_subscription(PointCloud2, '/mapping/historical_structure',
                                         self.on_driving_structure, self.history_qos),
                self.create_subscription(PointCloud2, '/visualization/confirmed_obstacle_cells',
                    self.live_voxels.on_memory, qos_profile_sensor_data),
                self.create_subscription(PointCloud2, '/obstacles/deskewed',
                    lambda msg: setattr(self, 'driving_scan', msg), qos_profile_sensor_data),
                self.create_subscription(PoseStamped, '/perception/deskewed_ground_plane',
                    lambda msg: setattr(self, 'driving_ground', msg), qos_profile_sensor_data),
            ]
        empty = self.live_voxels.expire(self.get_clock().now(),force=not self.localized)
        if empty is not None:self.live.publish(empty)
        self.on_driving_structure(None)
        message, ground = self.driving_scan, self.driving_ground
        if not self.localized or message is None:
            return
        stamp, discard = live_scan_stamp(message, ground, self.get_clock().now())
        if discard:
            self.driving_scan = None
        if stamp is None:
            return
        try:
            transform = self.driving_tf.lookup_transform('odom_lio', message.header.frame_id, stamp)
        except TransformException:
            return
        self.driving_scan = None
        try:
            self.live.publish(self.live_voxels.update(message, ground, transform.transform))
        except (AssertionError, BufferError, KeyError, TypeError, ValueError) as error:
            self.get_logger().warning('Live driving display update skipped: '+str(error), throttle_duration_sec=5.)

    def on_driving_structure(self, message):
        try:
            layers = self.wall_history.update(
                message, self.live_voxels.memory if self.localized else None,
                self.get_clock().now(), self.driving_tf)
            if layers is None:
                return
            previous = self.previous_structure
            if previous is None or any(a.data!=b.data or a.header.frame_id!=b.header.frame_id
                                       for a,b in zip(previous,layers)):
                for publisher,display in zip([self.structure]+self.structure_lods,layers):
                    publisher.publish(display)
                self.previous_structure = layers
        except (AssertionError, BufferError, KeyError, TypeError, ValueError) as error:
            self.get_logger().warning('3D structure update skipped: '+str(error), throttle_duration_sec=5.)

    def on_localization_valid(self, message):
        self.localized = message.data
        if not self.localized:
            # Clear the latched colored historical overlay, not the saved map.
            # Otherwise a stopped estimator still looks like live obstacles.
            empty = PointCloud2()
            empty.header.frame_id = 'map'
            empty.header.stamp = self.get_clock().now().to_msg()
            empty.height = 1
            empty.point_step = 16
            empty.fields = [PointField(name=k, offset=4*i, datatype=PointField.FLOAT32, count=1)
                            for i, k in enumerate(('x', 'y', 'z', 'intensity'))]
            self.output.publish(empty)

    @staticmethod
    def validate(parameters):
        for p in parameters:
            if p.name == 'display_resolution' and (
                    not isinstance(p.value, (float, int)) or isinstance(p.value, bool) or
                    not math.isfinite(p.value) or p.value <= 0.):
                return SetParametersResult(successful=False, reason='Resolution must be positive')
        return SetParametersResult(successful=True)

    def on_cloud(self, message):
        if not self.localized:
            return
        if self.output.get_subscription_count() == 0:
            return
        if not self.get_parameter('enabled').value:
            self.output.publish(message)
            return
        try:
            fields = {f.name: f for f in message.fields}
            names = ('x', 'y', 'z', 'intensity')
            if not all(k in fields and fields[k].datatype == PointField.FLOAT32 and
                       fields[k].count == 1 and fields[k].offset + 4 <= message.point_step
                       for k in names):
                raise ValueError('Expected float32 XYZ and terrain cost')
            if (message.row_step < message.width * message.point_step or
                    len(message.data) < message.height * message.row_step):
                raise ValueError('Truncated terrain display cloud')
            endian = '>' if message.is_bigendian else '<'
            dtype = np.dtype(dict(names=names, formats=[endian+'f4']*4,
                                  offsets=[fields[k].offset for k in names],
                                  itemsize=message.point_step))
            data = np.ndarray((message.height, message.width), dtype=dtype, buffer=message.data,
                              strides=(message.row_step, message.point_step))
            values = np.column_stack([data[k].ravel() for k in names])
            values = values[np.isfinite(values).all(axis=1)]
            points, costs = values[:, :3], values[:, 3]
            resolution = float(self.get_parameter('display_resolution').value)
            if not math.isfinite(resolution) or resolution <= 0.:
                raise ValueError('Invalid display resolution')
            if len(points):
                points, costs = coarsen_surface(points, costs, resolution)
            output = PointCloud2()
            output.header = message.header
            output.height, output.width = 1, len(points)
            output.point_step, output.row_step = 16, 16*len(points)
            output.is_dense = True
            output.fields = [PointField(name=k, offset=4*i, datatype=PointField.FLOAT32, count=1)
                             for i, k in enumerate(names)]
            output.data = array('B', np.asarray(np.column_stack([points, costs]), dtype='<f4').tobytes())
            self.output.publish(output)
            size = (message.width * message.height, len(points))
            if size != self.last_size:
                self.get_logger().info('Historical display: %d -> %d squares, %.3f m bins' %
                                       (*size, resolution), throttle_duration_sec=5.)
                self.last_size = size
        except (ValueError, TypeError, OverflowError) as error:
            self.get_logger().warning('Display update skipped: '+str(error), throttle_duration_sec=5.)


def process_identity(pid):
    try:
        fields = Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()
        return fields[19] if fields[0] != 'Z' else None
    except (OSError, IndexError):
        return None


def main():
    rclpy.init()
    node = EnvironmentTerrainDisplay()
    owner = int(node.get_parameter('parent_launch_pid').value) or os.getppid()
    identity = process_identity(owner)
    try:
        while rclpy.ok() and identity is not None and process_identity(owner) == identity:
            rclpy.spin_once(node, timeout_sec=.5)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
