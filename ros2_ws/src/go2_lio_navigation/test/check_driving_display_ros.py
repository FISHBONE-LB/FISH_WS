#!/usr/bin/env python3
"""Check the restored 3-D reference display with isolated synthetic topics."""
import os
from pathlib import Path
import signal
import subprocess
import time

import numpy as np
from go2_navigation.driving_cloud import STRUCTURE_SIZE
import rclpy
from rclpy.qos import DurabilityPolicy, QoSProfile
from sensor_msgs.msg import PointCloud2, PointField
from sensor_msgs_py.point_cloud2 import create_cloud, read_points
from std_msgs.msg import Bool, Header


def main():
    if os.environ.get('ROS_LOCALHOST_ONLY') != '1' or os.environ.get('ROS_DOMAIN_ID') != '95':
        raise SystemExit('Requires isolated ROS_DOMAIN_ID=95 and ROS_LOCALHOST_ONLY=1')
    rclpy.init()
    node = rclpy.create_node('driving_display_fixture')
    latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
    valid = node.create_publisher(Bool, '/lio/localization_valid', latched)
    reference = node.create_publisher(PointCloud2, '/mapping/historical_structure', latched)
    received = []
    distant={'_medium':[],'_far':[]}
    node.create_subscription(PointCloud2, '/visualization/standalone_structure_voxels',
                             received.append, latched)
    for suffix,history in distant.items():
        node.create_subscription(PointCloud2,'/visualization/standalone_structure_voxels'+suffix,
                                 history.append,latched)
    script = Path(__file__).resolve().parents[1]/'scripts/environment_terrain_display.py'
    process = subprocess.Popen(['/usr/bin/python3', str(script), '--ros-args',
                                '-p', 'parent_launch_pid:='+str(os.getpid())])

    def until(predicate, timeout=6):
        end = time.monotonic()+timeout
        while time.monotonic() < end:
            rclpy.spin_once(node, timeout_sec=.02)
            if predicate():return
        raise AssertionError('Timed out waiting for display-only composition')

    try:
        until(lambda: valid.get_subscription_count()>0)
        valid.publish(Bool(data=True))
        fields = [PointField(name=n, offset=4*i, datatype=7, count=1)
                  for i,n in enumerate(('x','y','z','height_above_ground'))]
        samples = np.array([[.01,.01,-.35,0.],[.02,.02,-.29,.06],
                            [.02,.02,.10,.45],[1.01,.01,-.35,0.],
                            [2.01,.01,-.28,.07]], dtype=np.float32)
        message = create_cloud(Header(frame_id='map'), fields, samples)
        original = bytes(message.data)
        reference.publish(message)
        until(lambda: len(received)>0)
        data = read_points(received[-1])
        assert received[-1].width==4
        np.testing.assert_allclose(sorted(data['z']+STRUCTURE_SIZE/2), [-.35,-.35,-.28,.10], atol=1.e-6)
        before = len(received)
        message.header.stamp = node.get_clock().now().to_msg()
        reference.publish(message)
        end = time.monotonic()+.5
        while time.monotonic()<end:rclpy.spin_once(node, timeout_sec=.02)
        assert len(received)==before
        assert bytes(message.data)==original
        fields.append(PointField(name='display_size',offset=16,datatype=7,count=1))
        lod=np.array([[.01,.01,-.35,0.,.08],[4.01,.01,-.20,.15,.16],
                      [9.01,.01,.10,.45,.32]],dtype=np.float32)
        reference.publish(create_cloud(Header(frame_id='map'),fields,lod))
        until(lambda:received[-1].width==1 and all(v and v[-1].width==1 for v in distant.values()))
        for history,size,z in ((received,.08,-.35),(distant['_medium'],.16,-.20),
                               (distant['_far'],.32,.10)):
            np.testing.assert_allclose(read_points(history[-1])['z']+size/2,z,atol=1.e-6)
        reference.publish(create_cloud(Header(frame_id='map'),fields,[]))
        until(lambda:received[-1].width==0 and all(v[-1].width==0 for v in distant.values()))
        print('PASS unified 3-D ground/structure cloud, supported duplicate merge, '
              'raised/unsupported samples retained, unchanged input, no stamp-only republish; '
              'three disjoint LOD clouds retain height and clear removed geometry', flush=True)
    finally:
        process.send_signal(signal.SIGINT)
        process.wait(timeout=5)
        node.destroy_node();rclpy.shutdown()


if __name__=='__main__':main()
