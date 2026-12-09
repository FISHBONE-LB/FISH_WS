#!/usr/bin/python3
"""Continuous stationary mapping without adding pose-graph vertices."""
import os
if os.environ.get('ROS_DOMAIN_ID')!='97' or os.environ.get('ROS_LOCALHOST_ONLY')!='1':
    raise SystemExit('Requires isolated ROS_DOMAIN_ID=97 and ROS_LOCALHOST_ONLY=1')
import json,math,signal,subprocess,time,sys
from pathlib import Path
import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped,TransformStamped
from nav_msgs.msg import Odometry,Path as NavPath
from std_msgs.msg import Bool
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py.point_cloud2 import read_points
from rclpy.qos import QoSProfile,DurabilityPolicy,qos_profile_sensor_data
from tf2_ros import StaticTransformBroadcaster
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from environment_mapper import cloud_message,xyz_from_cloud

def main():
    rclpy.init();node=rclpy.create_node('stationary_keyframe_fixture')
    latched=QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL)
    valid=node.create_publisher(Bool,'/lio/localization_valid',latched)
    path=node.create_publisher(NavPath,'/loop_closure/corrected_path',latched)
    body=node.create_publisher(PointCloud2,'/cloud_registered_body',qos_profile_sensor_data)
    odom=node.create_publisher(Odometry,'/Odometry_validated',1)
    ground=node.create_publisher(PoseStamped,'/perception/deskewed_ground_plane',1)
    received=[]
    node.create_subscription(PointCloud2,'/mapping/historical_structure',received.append,latched)
    broadcaster=StaticTransformBroadcaster(node)
    tf=TransformStamped();tf.header.frame_id='map';tf.child_frame_id='odom_lio'
    tf.transform.rotation.w=1.
    body_tf=TransformStamped();body_tf.header.frame_id='livox_frame';body_tf.child_frame_id='base_link_3d'
    body_tf.transform.rotation.w=1.;broadcaster.sendTransform([tf,body_tf])
    script=Path(__file__).resolve().parents[1]/'scripts/environment_mapper.py'
    log_path=Path(__file__).resolve().parents[4]/'reports/stationary_keyframes_node.log'
    log=log_path.open('w')
    process=subprocess.Popen(['/usr/bin/python3',str(script),'--ros-args',
        '-p','update_rate:=4.0','-p','cloud_publish_rate:=4.0',
        '-p','reference_self_filter:=true','-p','self_filter_front_x:=0.3321600512'],stdout=log,stderr=subprocess.STDOUT)
    def spin(seconds):
        end=time.monotonic()+seconds
        while time.monotonic()<end:rclpy.spin_once(node,timeout_sec=.01)
    def until(predicate,timeout=6.):
        end=time.monotonic()+timeout
        while time.monotonic()<end:
            rclpy.spin_once(node,timeout_sec=.01)
            if predicate():return
        raise AssertionError('Timed out: '+str(log_path))
    try:
        until(lambda:body.get_subscription_count()>0 and odom.get_subscription_count()>0 and
              ground.get_subscription_count()>0)
        valid.publish(Bool(data=True));spin(.15)
        anchor=node.get_clock().now().to_msg()
        graph=NavPath();graph.header.frame_id='map'
        p=PoseStamped();p.header.frame_id='map';p.header.stamp=anchor;p.pose.orientation.w=1.
        graph.poses=[p];path.publish(graph)
        began=time.monotonic();next_frame=began;index=0;left_at=None;gone_at=None
        while time.monotonic()-began<4.:
            if time.monotonic()>=next_frame:
                stamp=node.get_clock().now().to_msg()
                pose=Odometry();pose.header.frame_id='odom_lio';pose.header.stamp=stamp
                pose.child_frame_id='livox_frame';pose.pose.pose.orientation.w=1.
                # Two scan cycles observe the same floor with different
                # vertical pose errors. Its original ground class must survive.
                pose.pose.pose.position.z=.12*((index//4)%2);odom.publish(pose)
                plane=PoseStamped();plane.header.frame_id='livox_frame';plane.header.stamp=stamp
                plane.pose.position.z=-.35;plane.pose.orientation.w=1.;ground.publish(plane)
                angle=(index%4)*math.pi/2
                c,s=math.cos(angle),math.sin(angle)
                points=np.array([(c*x-s*y,s*x+c*y,-.35) for x in np.arange(.8,1.4,.06)
                                 for y in np.arange(.2,.6,.06)]+[(1.,.5,.20),
                                     (.1,.1,-.23),(.1,.1,-.35),(.4,.1,-.11)])
                if time.monotonic()-began<1.:
                    points=np.vstack((points,[[.8,0.,.25]]))
                elif left_at is None:left_at=time.monotonic()
                body.publish(cloud_message(points,stamp,'livox_frame'))
                next_frame+=1./15.;index+=1
            spin(.005)
            if left_at and received and gone_at is None:
                a=xyz_from_cloud(received[-1]);person=(np.abs(a[:,0]-.8)<.04)&(np.abs(a[:,1])<.04)&(a[:,2]>.1)
                if not person.any():gone_at=time.monotonic()
        assert process.poll() is None
        assert len(received)>=4,len(received)
        points=xyz_from_cloud(received[-1]);floor=points[points[:,2]<-.2]
        own_xy=(np.abs(points[:,0]-.1)<.04)&(np.abs(points[:,1]-.1)<.04)
        assert np.any(own_xy&(points[:,2]<-.21)),'Measured floor under body was lost'
        assert not np.any(own_xy&(points[:,2]>-.21)),'Body self return leaked into history'
        assert np.any((np.abs(points[:,0]-.4)<.04)&(np.abs(points[:,1]-.1)<.04)&
                      (points[:,2]>-.15)),'Real front obstacle was removed'
        quadrants={(int(x>0),int(y>0)) for x,y in floor[:,:2]}
        assert len(quadrants)==4,quadrants
        samples=read_points(received[-1]);ground_points=samples['z']<-.15
        assert np.all(samples['height_above_ground'][ground_points]==0.),'Captured ground became a raised historical band'
        assert gone_at is not None and gone_at-left_at<1.8,(left_at,gone_at)
        assert len(graph.poses)==1
        # A correction must move this active keyframe, not create a second copy.
        graph.poses[0].pose.position.x=.4;path.publish(graph)
        until(lambda: received and np.any((np.abs(xyz_from_cloud(received[-1])[:,0]-1.4)<.04)&
                                         (xyz_from_cloud(received[-1])[:,2]>.1)))
        raised=xyz_from_cloud(received[-1]);raised=raised[raised[:,2]>.1]
        assert not np.any(np.abs(raised[:,0]-1.)<.04),raised
        valid.publish(Bool(data=False));spin(.5)
        before=len(received);spin(.6);assert len(received)==before
        print(json.dumps({'passed':True,'stationary_updates':before,'quadrants':4,
            'graph_vertices':1,'removed_object_display_seconds':round(gone_at-left_at,3),
            'capture_ground_labels_survive_vertical_bands':True,
            'acquisition_body_returns_filtered_floor_and_front_obstacle_retained':True,
            'loop_correction_without_ghost':True,'invalid_localization_stops_integration':True}))
    finally:
        process.send_signal(signal.SIGINT)
        try:process.wait(timeout=5.)
        except subprocess.TimeoutExpired:process.kill();process.wait(timeout=3.)
        log.close();node.destroy_node();rclpy.shutdown()

if __name__=='__main__':main()
