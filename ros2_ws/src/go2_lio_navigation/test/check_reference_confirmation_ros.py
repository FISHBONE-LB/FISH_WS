#!/usr/bin/python3
"""Isolated body-centred evidence, reference admission and loop-correction check."""
import os
if os.environ.get('ROS_DOMAIN_ID')!='98' or os.environ.get('ROS_LOCALHOST_ONLY')!='1':
    raise SystemExit('Requires isolated ROS_DOMAIN_ID=98 and ROS_LOCALHOST_ONLY=1')
import json,math,signal,subprocess,sys,time
from pathlib import Path
import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped,TransformStamped
from nav_msgs.msg import Odometry,Path as NavPath
from sensor_msgs.msg import PointCloud2,PointField
from sensor_msgs_py.point_cloud2 import create_cloud
from std_msgs.msg import Bool,Header
from rclpy.qos import QoSProfile,DurabilityPolicy,qos_profile_sensor_data
from tf2_ros import StaticTransformBroadcaster
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from environment_mapper import cloud_message,xyz_from_cloud
from environment_grid import pose_matrix,transform_points


def main():
    rclpy.init();node=rclpy.create_node('reference_confirmation_fixture')
    latched=QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL)
    valid=node.create_publisher(Bool,'/lio/localization_valid',latched)
    path=node.create_publisher(NavPath,'/loop_closure/corrected_path',latched)
    body=node.create_publisher(PointCloud2,'/cloud_registered_body',qos_profile_sensor_data)
    odom=node.create_publisher(Odometry,'/Odometry_validated',10)
    ground=node.create_publisher(PoseStamped,'/perception/deskewed_ground_plane',10)
    rays=node.create_publisher(PointCloud2,'/unitree/near_clearance_segments',qos_profile_sensor_data)
    clearing_mode=None
    received=[]
    node.create_subscription(PointCloud2,'/mapping/historical_structure',received.append,latched)
    broadcaster=StaticTransformBroadcaster(node)
    offset=.2821600512
    tf=TransformStamped();tf.header.frame_id='map';tf.child_frame_id='odom_lio';tf.transform.rotation.w=1.
    mount=TransformStamped();mount.header.frame_id='livox_frame';mount.child_frame_id='base_link_3d'
    mount.transform.translation.x=-offset;mount.transform.rotation.w=1.
    broadcaster.sendTransform([tf,mount])
    script=Path(__file__).resolve().parents[1]/'scripts/environment_mapper.py'
    log_path=Path(__file__).resolve().parents[4]/'reports/reference_confirmation_node.log'
    log=log_path.open('w')
    process=subprocess.Popen(['/usr/bin/python3',str(script),'--ros-args',
        '-p','update_rate:=4.0','-p','cloud_publish_rate:=4.0',
        '-p','reference_structure_confirmation:=true','-p','reference_self_filter:=true',
        '-p','self_filter_front_x:=0.3321600512'],stdout=log,stderr=subprocess.STDOUT)
    def spin(seconds):
        end=time.monotonic()+seconds
        while time.monotonic()<end:rclpy.spin_once(node,timeout_sec=.01)
    def has(point):
        return received and np.any(np.linalg.norm(xyz_from_cloud(received[-1])-point,axis=1)<.025)
    graph=NavPath();graph.header.frame_id='map'
    world_floor=np.array([[x,y,-.35] for x in np.arange(-.5,1.6,.1)
                          for y in np.arange(-.5,.6,.1)])
    low_obstacle=np.array([.61,.11,-.24])  # 11 cm above measured ground.
    fixed=np.vstack((world_floor,low_obstacle,[[1.4,.2,-.20],[1.4,.3,.60]]))
    def stage(x,yaw,correction=0.,append=True):
        sensor=(x+offset*math.cos(yaw),offset*math.sin(yaw),0.,0.,0.,math.sin(yaw/2),math.cos(yaw/2))
        stamp=node.get_clock().now().to_msg()
        if append:
            p=PoseStamped();p.header.frame_id='map';p.header.stamp=stamp
            p.pose.position.x=sensor[0]+correction;p.pose.position.y=sensor[1]
            p.pose.orientation.z=sensor[5];p.pose.orientation.w=sensor[6]
            graph.poses.append(p)
        path.publish(graph)
        began=time.monotonic();next_frame=began
        while time.monotonic()-began<1.8:
            if time.monotonic()>=next_frame:
                stamp=node.get_clock().now().to_msg()
                pose=Odometry();pose.header.frame_id='odom_lio';pose.header.stamp=stamp
                pose.child_frame_id='livox_frame';pose.pose.pose.position.x=sensor[0]
                pose.pose.pose.position.y=sensor[1];pose.pose.pose.orientation.z=sensor[5]
                pose.pose.pose.orientation.w=sensor[6];odom.publish(pose)
                plane=PoseStamped();plane.header.frame_id='livox_frame';plane.header.stamp=stamp
                plane.pose.position.z=-.35;plane.pose.orientation.w=1.;ground.publish(plane)
                points=transform_points(fixed,np.linalg.inv(pose_matrix(sensor)))
                # This body-relative return follows the dog instead of a
                # fixed world surface, while the fixed near object does not.
                points=np.vstack((points,[[.4-offset,-.3,-.20]]))
                body.publish(cloud_message(points,stamp,'livox_frame'))
                if clearing_mode is not None:
                    origin=np.asarray(sensor[:3])
                    direction=low_obstacle-origin
                    endpoint=origin+direction*((world_floor[0,2]-origin[2])/direction[2])
                    endpoints=np.array([endpoint+[0.,-.002,0.],endpoint+[0.,.002,0.]])
                    if clearing_mode=='occupied':endpoints=np.vstack((endpoints,low_obstacle))
                    local=transform_points(endpoints,np.linalg.inv(pose_matrix(sensor)))
                    fields=[PointField(name=n,offset=4*i,datatype=7,count=1) for i,n in
                        enumerate(('x','y','z','origin_x','origin_y','origin_z'))]
                    rays.publish(create_cloud(Header(stamp=stamp,frame_id='livox_frame'),fields,
                        np.column_stack((local,np.zeros_like(local))).astype(np.float32)))
                next_frame+=1./15.
            spin(.01)
        assert process.poll() is None,log_path
    try:
        end=time.monotonic()+6.
        while not (body.get_subscription_count() and odom.get_subscription_count() and ground.get_subscription_count()):
            assert time.monotonic()<end,log_path
            spin(.02)
        valid.publish(Bool(data=True));spin(.2)
        stage(0.,0.)
        assert received,'No reference published'
        assert has([1.4,.3,.60]),'Far taller structure missing'
        assert not has([1.4,.2,-.20]),'Single far low view became permanent structure'
        assert has([0.,0.,-.35]),'Acquisition ground under body missing'
        assert not has(low_obstacle),'Single near view became permanent structure'
        stage(0.,math.pi/2)
        assert not has(low_obstacle),'Sensor offset during rotation faked body translation'
        stage(.25,math.pi/2)
        assert not has(low_obstacle),'Only two body locations confirmed low structure'
        # Keep the fixed object outside the body's self-filter at the third
        # viewpoint; moving onto the object cannot be corroborating evidence.
        stage(-.25,math.pi/2)
        assert has(low_obstacle),'Three translated views did not confirm fixed low structure'
        if '--clearing' in sys.argv:
            clearing_mode='occupied'
            stage(.25,0.)
            assert has(low_obstacle),'Current return must veto historical clearing'
            clearing_mode='free'
            fixed=np.vstack((world_floor,[[1.4,.2,-.20]]))
            stage(.25,0.,append=False)
            stage(.25,0.,append=False)
            assert not has(low_obstacle),'Measured crossing rays did not clear old keyframes'
            assert has([0.,0.,-.35]),'Clearing erased real floor'
            assert has([1.4,.2,-.20]),'Clearing erased a different real object'
            print('PASS independent reference clearing: current hit veto, repeated measured crossings remove old structure, floor and other objects retained',flush=True)
            return
        for transient in ([.4,-.3,-.20],[.3,.4,-.20],[.55,.4,-.20],[.05,.4,-.20]):
            assert not has(transient),'Body-relative transient became a historical trail'
        for p in graph.poses:p.pose.position.x+=.4
        stage(-.25,math.pi/2,correction=.4,append=False)
        assert has(low_obstacle+[.4,0.,0.]),'Confirmed structure did not follow graph correction'
        assert not has(low_obstacle),'Loop correction left old structure behind'
        print(json.dumps({'passed':True,'near_structure_pending_until_translated':True,
            'in_place_sensor_arc_does_not_confirm':True,'measured_ground_retained':True,
            'far_structure_retained':True,'body_relative_trails_rejected':True,
            'loop_correction_moves_evidence_without_ghosts':True,'reference_updates':len(received)}))
    finally:
        process.send_signal(signal.SIGINT)
        try:process.wait(timeout=5.)
        except subprocess.TimeoutExpired:process.kill();process.wait(timeout=3.)
        log.close();node.destroy_node();rclpy.shutdown()


if __name__=='__main__':main()
