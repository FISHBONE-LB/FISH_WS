#!/usr/bin/env python3
"""Measure installed Nav2 smoother transitions, without any robot interface."""
import json
import os
from pathlib import Path
import signal
import subprocess
import tempfile
import time

if os.environ.get('ROS_DOMAIN_ID') != '96' or os.environ.get('ROS_LOCALHOST_ONLY') != '1':
    raise SystemExit('Requires isolated ROS_DOMAIN_ID=96 and ROS_LOCALHOST_ONLY=1')
os.environ['CYCLONEDDS_URI'] = (
    '<CycloneDDS><Domain><General><AllowMulticast>false</AllowMulticast></General>'
    '<Discovery><ParticipantIndex>auto</ParticipantIndex><Peers>'
    '<Peer Address="127.0.0.1"/></Peers></Discovery></Domain></CycloneDDS>')
import rclpy
from geometry_msgs.msg import Twist
from lifecycle_msgs.srv import ChangeState
from lifecycle_msgs.msg import Transition
from rclpy.qos import qos_profile_sensor_data
import yaml


def main():
    root=Path(__file__).resolve().parents[4]
    params=yaml.safe_load((root/'ros2_ws/src/go2_navigation/config/nav2_params.yaml').read_text())['velocity_smoother']
    rclpy.init();node=rclpy.create_node('smoother_transition_fixture')
    children=[];outputs={True:[],False:[]};command=Twist();publishers=[]
    def spin(seconds):
        end=time.monotonic()+seconds
        while time.monotonic()<end:rclpy.spin_once(node,timeout_sec=.005)
    report={}
    try:
        with tempfile.TemporaryDirectory(prefix='go2_smoother_transition_') as work:
            for scaling in (True,False):
                name='transition_'+str(scaling).lower()
                cfg={'ros__parameters':dict(params['ros__parameters'],scale_velocities=scaling)}
                path=Path(work)/(name+'.yaml');path.write_text(yaml.safe_dump({name:cfg}))
                log=(Path(work)/(name+'.log')).open('w')
                p=subprocess.Popen(['/opt/ros/humble/lib/nav2_velocity_smoother/velocity_smoother',
                    '--ros-args','--params-file',str(path),'-r','__node:='+name,
                    '-r','cmd_vel:=/'+name+'/input','-r','cmd_vel_smoothed:=/'+name+'/output'],
                    stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                children.append((p,log))
                publishers.append(node.create_publisher(Twist,'/'+name+'/input',1))
                node.create_subscription(Twist,'/'+name+'/output',lambda m,k=scaling:
                    outputs[k].append((time.monotonic(),m.linear.x,m.angular.z)),qos_profile_sensor_data)
                client=node.create_client(ChangeState,'/'+name+'/change_state')
                assert client.wait_for_service(timeout_sec=5.)
                for transition in (Transition.TRANSITION_CONFIGURE,Transition.TRANSITION_ACTIVATE):
                    future=client.call_async(ChangeState.Request(transition=Transition(id=transition)))
                    rclpy.spin_until_future_complete(node,future,timeout_sec=3.)
                    assert future.done() and future.result().success
                node.destroy_client(client)
            node.create_timer(.025,lambda:[p.publish(command) for p in publishers])
            for phase,vx,wz in (('cruise',.55,0.),('left',.55,.7),('right',.55,-.7),
                                ('pivot',0.,1.),('walk_after_pivot',.3,.4),('stop',0.,0.)):
                command.linear.x,command.angular.z=vx,wz;started=time.monotonic();spin(1.6)
                for scaling in (True,False):
                    rows=[r for r in outputs[scaling] if r[0]>=started]
                    assert len(rows)>50
                    report.setdefault(str(scaling),{})[phase]={
                        'minimum_forward':min(r[1] for r in rows),
                        'mean_forward':sum(r[1] for r in rows)/len(rows),
                        'final':[rows[-1][1],rows[-1][2]],
                    }
            result=root/'reports/smoother_transition_measurement_20261207.json'
            result.write_text(json.dumps(report,indent=2)+'\n')
            print(json.dumps(report,indent=2),flush=True)
    finally:
        for p,_ in children:
            if p.poll() is None:os.killpg(p.pid,signal.SIGINT)
        for p,log in children:
            try:p.wait(timeout=5.)
            except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait(timeout=3.)
            log.close()
            assert p.returncode in (0,-signal.SIGINT),p.returncode
        node.destroy_node();rclpy.shutdown()


if __name__=='__main__':main()
