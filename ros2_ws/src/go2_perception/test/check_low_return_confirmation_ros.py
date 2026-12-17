#!/usr/bin/python3
"""Exercise L1 outlier confirmation at the ROS boundary, off hardware."""
import math
import os
import signal
import subprocess
import time

if os.environ.get('ROS_DOMAIN_ID') != '84' or os.environ.get('ROS_LOCALHOST_ONLY') != '1':
    raise SystemExit('Requires isolated ROS_DOMAIN_ID=84 and ROS_LOCALHOST_ONLY=1')

import rclpy
from ament_index_python.packages import get_package_prefix
from nav_msgs.msg import Odometry
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan, PointCloud2, PointField
from sensor_msgs_py import point_cloud2
from std_msgs.msg import Header


def main():
    rclpy.init()
    node = rclpy.create_node('low_return_confirmation_test')
    exe = get_package_prefix('go2_perception') + '/lib/go2_perception/pointcloud_to_laserscan_node'
    process = subprocess.Popen([exe, '--ros-args',
        '-p', 'target_frame:=body', '-p', 'ground_pose_topic:=/test/pose',
        '-p', 'ground_filter_enabled:=true', '-p', 'confirm_low_returns:=true',
        '-p', 'require_ground_for_scan:=true', '-p', 'observed_free_space_only:=true',
        '-p', 'observed_clearance_in_intensities:=true', '-p', 'height_in_intensities:=true',
        '-p', 'point_spread_radius:=0.0', '-p', 'max_fill_gap_bins:=0',
        '-p', 'angle_increment:=0.00698', '-p', 'range_max:=5.5',
        '-p', 'scan_mirror_topic:=/test/safety', '-p', 'obstacle_mirror_topic:=/test/raw',
        '-r', 'cloud_in:=/test/cloud', '-r', 'scan:=/test/scan',
        '-r', 'obstacle_points:=/test/obstacles', '--log-level', 'warn'])
    latest = {}
    for topic, kind in [('scan', LaserScan), ('safety', LaserScan),
                        ('obstacles', PointCloud2), ('raw', PointCloud2)]:
        node.create_subscription(kind, '/test/' + topic,
            lambda msg, key=topic: latest.update({key: msg}), qos_profile_sensor_data)
    poses = node.create_publisher(Odometry, '/test/pose', 10)
    clouds = node.create_publisher(PointCloud2, '/test/cloud', qos_profile_sensor_data)
    fields = [PointField(name=k, offset=i*4, datatype=7, count=1)
              for i, k in enumerate(('x', 'y', 'z'))]
    ground = [[x/10., y/10., -.32] for x in range(6, 36) for y in range(-12, 13)]
    # Exactly collinear floor return must not make a rejected hit's bin free.
    ground.append([1.3, .024, -.32])

    def spin(seconds):
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=.002)

    def send(points, measured=True, wait=True, pose_order='first'):
        stamp = node.get_clock().now().to_msg()
        pose = Odometry()
        pose.header = Header(stamp=stamp, frame_id='odom_lio')
        pose.child_frame_id = 'body'
        pose.pose.pose.orientation.w = 1.
        if pose_order == 'first':
            poses.publish(pose)
            spin(.008)  # Ensure the exact stamped pose is available to the projector.
        clouds.publish(point_cloud2.create_cloud(Header(stamp=stamp, frame_id='body'),
            fields, (ground if measured else []) + points))
        if pose_order == 'late':
            # Send odometry only after receiving the live scan. XYZ must
            # tolerate this ordering without holding up the safety output.
            end = time.monotonic() + 1.
            while latest['safety'].header.stamp != stamp:
                assert time.monotonic() < end, 'Safety scan waited for odometry'
                rclpy.spin_once(node, timeout_sec=.002)
            assert latest['obstacles'].header.stamp != stamp
            poses.publish(pose)
        if wait:
            end = time.monotonic() + 1.
            while time.monotonic() < end:
                spin(.002)
                if all(k in latest and latest[k].header.stamp == stamp
                       for k in ('scan', 'safety', 'obstacles', 'raw')):
                    break
            else:
                raise AssertionError('Missing acquisition-matched projector outputs')
        return stamp

    def count(expected):
        assert latest['obstacles'].width == expected, (latest['obstacles'].width, expected)
        assert latest['raw'].width == expected
        for a, b in zip(latest['scan'].ranges, latest['safety'].ranges):
            assert a == b or (math.isnan(a) and math.isnan(b)), 'Safety/map classification differs'

    try:
        spin(1.5)
        for _ in range(10):
            send([], wait=False)
            spin(.055)
        send([])
        count(0)
        spin(.025)
        point = [.65, .012, -.215]
        send([point])
        count(0)
        scan = latest['scan']
        index = int((math.atan2(point[1], point[0]) - scan.angle_min) / scan.angle_increment)
        assert math.isnan(scan.ranges[index]), 'Rejected endpoint manufactured free space'
        assert math.isnan(scan.intensities[index]), 'Rejected endpoint cleared a remembered obstacle'
        print('PASS isolated low outlier withheld from map, scan and memory; its ray stays unknown', flush=True)
        spin(.025)
        send([point])
        count(0)
        assert math.isfinite(latest['safety'].ranges[index])
        for expected in (0, 1):
            spin(.04)
            send([point])
            count(expected)
            assert math.isfinite(latest['safety'].ranges[index])
        print('PASS live protection on second hit, persistent XYZ after three accepted scans', flush=True)
        group = [[.63, y, -.215] for y in (-.12, -.095, -.07)]
        for _ in range(3):
            for hits in (group, group, [], [], []):
                spin(.04)
                send(hits)
                count(0)
                if hits:
                    assert any(math.isfinite(v) for v in latest['safety'].ranges)
        print('PASS intermittent front clusters stay on the safety scan without accumulating', flush=True)
        for expected in (0, 0, 3):
            spin(.04)
            send(group)
            count(expected)
            assert any(math.isfinite(v) for v in latest['safety'].ranges)
        print('PASS stable low front cluster enters the map', flush=True)
        spin(.025)
        send([[.7, -.3, -.19]])
        count(1)
        print('PASS suddenly appearing higher obstacle is immediate', flush=True)
        spin(.025)
        send([[.7, .3, -.215], [.7, .325, -.215], [.7, .35, -.215]])
        count(3)
        print('PASS connected 10.5 cm obstacle is immediate', flush=True)
        spin(.025)
        send([[.49, 0., -.215]])
        count(1)
        print('PASS point near body protection envelope is immediate', flush=True)
        lower = [[x, y, -.28] for x in (.44, .61) for y in (-.02, 0., .02)]
        burst = [[.44, 0., -.21], [.61, 0., -.19], [.63, 0., -.21]]
        for _ in range(3):
            spin(.04)
            send(lower)
            count(0)
            for _ in range(2):
                spin(.04)
                send(burst)
                count(0)
                assert any(abs(r - .44) < .01 for r in latest['safety'].ranges)
                assert any(abs(r - .44) < .01 for r in latest['scan'].ranges)
        spin(.04)
        send(burst)
        count(3)
        print('PASS alternating surfaces remain live, persistent low obstacles enter XYZ', flush=True)
        spin(.04)
        send(lower)
        mixed = [[.60, 0., -.21], [.61, 0., -.174], [.60, .02, .055]]
        spin(.04)
        send(mixed, pose_order='late')
        count(1)
        assert any(abs(r - .60) < .01 for r in latest['safety'].ranges)
        spin(.04)
        send(mixed, pose_order='missing')
        count(3)
        print('PASS late pose confirms only XYZ, missing pose retains all positives', flush=True)
        floor = [[x, y, -.32] for x in (.415, .435, .455) for y in (-.02, 0., .02)]
        for expected in (0, 1):
            spin(.04)
            send(floor + [[.435, 0., -.158]])
            count(expected)
            for name in ('safety', 'scan'):
                assert any(abs(r - .435) < .01 for r in latest[name].ranges)
        print('PASS isolated point over dense floor stays live and repeats into XYZ', flush=True)
        spin(.25)
        send([[.7, -.4, -.215]])
        count(1)
        print('PASS scan gap retains low positive obstacle', flush=True)
        spin(.025)
        send([[.7, -.4, -.215]], measured=False)
        count(1)
        assert any(f.name == 'positive_only' for f in latest['obstacles'].fields)
        print('PASS missing floor disables outlier filtering and retains positive evidence', flush=True)
    finally:
        if process.poll() is None:
            process.send_signal(signal.SIGINT)
        try:
            process.wait(timeout=6.)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
        node.destroy_node()
        rclpy.shutdown()
        assert process.returncode == 0, ('Native projector failed', process.returncode)


if __name__ == '__main__':
    main()
