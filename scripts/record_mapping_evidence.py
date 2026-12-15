#!/usr/bin/env python3
"""Read-only time-paired mapping evidence; no publishers, goals or robot controls."""
import argparse
import collections
import datetime
import json
from pathlib import Path
import signal
import time

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry, Path as NavPath
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py.point_cloud2 import read_points
from std_msgs.msg import Bool, String
from tf2_msgs.msg import TFMessage
from unitree_go.msg import LowState, SportModeState


def json_scalar(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(type(value).__name__)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--duration',type=float,default=20.)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if not 0.<args.duration<=120.:parser.error('Duration must be in (0,120] seconds')
    if args.output.suffix:parser.error('Output must be a filename prefix without suffix')
    if any(args.output.with_suffix(s).exists() for s in ('.json','.npz','.jsonl')):
        parser.error('Refusing to overwrite evidence')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    rclpy.init();node=rclpy.create_node('mapping_evidence_readonly')
    started=datetime.datetime.now().astimezone().isoformat();began=time.monotonic()
    rows=collections.defaultdict(list);arrays={};counts=collections.Counter();stopped=[False]
    journal=args.output.with_suffix('.jsonl').open('x',buffering=1)
    def ns(header):return header.stamp.sec*1000000000+header.stamp.nanosec
    def values(p):return [p.position.x,p.position.y,p.position.z,p.orientation.x,p.orientation.y,p.orientation.z,p.orientation.w]
    def add(name,value):
        row=[time.monotonic()-began]+value;rows[name].append(row)
        journal.write(json.dumps([name,row],default=json_scalar)+'\n')
    def cloud(name,m):
        fields=[f for f in ('x','y','z','height_above_ground','rgb','display_size','origin_x','origin_y','origin_z') if any(v.name==f for v in m.fields)]
        data=read_points(m,field_names=fields)
        key=name+'_%04d'%counts[name];counts[name]+=1
        arrays[key]=np.column_stack([data[f] for f in fields])
        add(name,[ns(m.header),m.header.frame_id,fields,key])
    transient=QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL)
    for name,topic in [('raw','/utlidar/cloud'),('rays','/unitree/near_clearance_segments'),
                       ('body','/cloud_registered_body'),('obstacles','/obstacles/deskewed'),
                       ('history','/mapping/historical_structure'),
                       ('display','/visualization/navigation_structure_voxels'),
                       ('live','/visualization/navigation_live_voxels')]:
        node.create_subscription(PointCloud2,topic,lambda m,n=name:cloud(n,m),
            transient if name in ('history','display') else qos_profile_sensor_data)
    for topic in ('/Odometry','/Odometry_validated','/odom'):
        node.create_subscription(Odometry,topic,lambda m,t=topic:add(t,[ns(m.header),m.header.frame_id,m.child_frame_id,values(m.pose.pose)]),qos_profile_sensor_data)
    node.create_subscription(PoseStamped,'/perception/deskewed_ground_plane',
        lambda m:add('ground',[ns(m.header),m.header.frame_id,values(m.pose)]),qos_profile_sensor_data)
    def sport(m):
        add('sport',[int(m.stamp.sec)*1000000000+int(m.stamp.nanosec),int(m.mode),int(m.gait_type),float(m.body_height),list(map(float,m.position)),list(map(float,m.velocity)),float(m.yaw_speed),list(map(float,m.imu_state.rpy)),list(map(float,m.foot_position_body)),list(map(float,m.foot_speed_body)),list(map(int,m.foot_force))])
    node.create_subscription(SportModeState,'/lf/sportmodestate',sport,qos_profile_sensor_data)
    for topic in ('/lowstate','/lf/lowstate'):
        node.create_subscription(LowState,topic,lambda m,t=topic:add(t,[int(m.tick),[[float(v.q),float(v.dq),float(v.tau_est)] for v in m.motor_state[:12]],list(map(float,m.imu_state.rpy)),list(map(int,m.foot_force))]),qos_profile_sensor_data)
    node.create_subscription(NavPath,'/loop_closure/corrected_path',lambda m:add('graph',[ns(m.header),m.header.frame_id,[[ns(p.header)]+values(p.pose) for p in m.poses]]),transient)
    def transforms(m):
        for t in m.transforms:
            if ((t.header.frame_id=='map' and t.child_frame_id=='odom_lio') or
                (t.header.frame_id=='base_link_3d' and t.child_frame_id=='unitree_lidar_aligned')):
                p,q=t.transform.translation,t.transform.rotation
                add('tf',[ns(t.header),t.header.frame_id,t.child_frame_id,[p.x,p.y,p.z,q.x,q.y,q.z,q.w]])
    node.create_subscription(TFMessage,'/tf',transforms,qos_profile_sensor_data)
    node.create_subscription(TFMessage,'/tf_static',transforms,transient)
    node.create_subscription(Bool,'/lio/localization_valid',lambda m:add('valid',[m.data]),transient)
    for topic in ('/unitree/navigation_source/status','/loop_closure/status'):
        node.create_subscription(String,topic,lambda m,t=topic:add(t,[m.data]),transient)
    def end(*_):stopped[0]=True
    signal.signal(signal.SIGINT,end);signal.signal(signal.SIGTERM,end)
    print('READY readonly mapping evidence '+str(args.output),flush=True)
    try:
        while not stopped[0] and time.monotonic()-began<args.duration:rclpy.spin_once(node,timeout_sec=.01)
    finally:
        result={'started_at':started,'duration_s':time.monotonic()-began,'controls_published':False,'rows':dict(rows)}
        encoded=json.dumps(result,ensure_ascii=False,default=json_scalar)
        # The NPZ also embeds its headers/poses so metadata remains attached to
        # every cloud even if a later sidecar write is interrupted.
        arrays['metadata_json_utf8']=np.frombuffer(encoded.encode('utf-8'),dtype=np.uint8)
        np.savez_compressed(args.output.with_suffix('.npz'),**arrays)
        temporary=args.output.with_suffix('.tmp');temporary.write_text(encoded)
        temporary.replace(args.output.with_suffix('.json'))
        journal.close();node.destroy_node();rclpy.shutdown()
        print(json.dumps({'saved':str(args.output),'counts':dict(counts),'sport':len(rows['sport']),'ground':len(rows['ground'])}),flush=True)


if __name__=='__main__':main()
