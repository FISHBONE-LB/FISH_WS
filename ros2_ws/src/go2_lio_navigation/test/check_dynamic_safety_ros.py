#!/usr/bin/python3
"""Exercise dynamic/occluded input and StopMove feedback on localhost only."""
import os
if os.environ.get('ROS_DOMAIN_ID') != '86' or os.environ.get('ROS_LOCALHOST_ONLY') != '1':
    raise SystemExit('Requires isolated ROS_DOMAIN_ID=86 and ROS_LOCALHOST_ONLY=1')
os.environ['CYCLONEDDS_URI'] = ('<CycloneDDS><Domain><General><AllowMulticast>false</AllowMulticast>'
    '</General><Discovery><ParticipantIndex>auto</ParticipantIndex><Peers>'
    '<Peer Address="127.0.0.1"/></Peers></Discovery></Domain></CycloneDDS>')
import json
import math
from pathlib import Path
import signal
import subprocess
import time
from array import array
import numpy as np
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from unitree_near_guard import ROTATION, TRANSLATION
from go2_navigation.safety_geometry import configured_protection
import rclpy
from geometry_msgs.msg import PointStamped, TwistStamped, Twist, PolygonStamped, Point32
from nav_msgs.msg import Odometry
from sensor_msgs.msg import LaserScan, PointCloud2, PointField
from std_msgs.msg import String
from unitree_api.msg import Request
from unitree_go.msg import SportModeState
from rclpy.qos import qos_profile_sensor_data


def main():
    root = Path(__file__).resolve().parents[4]
    front, rear, half_width = configured_protection()
    wall_bin = round(math.atan2(.25, front-.08) / .01)
    wall_range = .25 / math.sin(wall_bin * .01)
    rclpy.init()
    n = rclpy.create_node('dynamic_safety_isolated_fixture')
    children = []
    samples, turns, diagnostics, requests = [], [], [], []
    raw_pub = n.create_publisher(PointCloud2, '/livox/lidar', qos_profile_sensor_data)
    unitree_raw_pub = n.create_publisher(PointCloud2, '/utlidar/cloud', qos_profile_sensor_data)
    unitree_body_pub = n.create_publisher(PointCloud2, '/utlidar/cloud_base', qos_profile_sensor_data)
    scan_pub = n.create_publisher(LaserScan, '/scan_safety', qos_profile_sensor_data)
    footprint_pub = n.create_publisher(PolygonStamped, '/local_costmap/published_footprint', 1)
    command_pub = n.create_publisher(Twist, '/cmd_vel_safe', 1)
    planned_pub = n.create_publisher(Twist, '/cmd_vel_nav', 1)
    sport_pub = n.create_publisher(SportModeState, '/lf/sportmodestate', 1)
    odom_pub = n.create_publisher(Odometry, '/odom', 1)
    def on_output(message):
        now = time.monotonic()
        samples.append((now, message.linear.x))
        turns.append((now, message.angular.z))

    n.create_subscription(Twist, '/cmd_vel_guarded', on_output, 1)
    n.create_subscription(String, '/safety/motion_diagnostics', lambda m: diagnostics.append(json.loads(m.data)), 1)
    n.create_subscription(Request, '/api/sport/request', lambda m: requests.append(
        (time.monotonic(), m.header.identity.api_id)), 10)
    rejections = []
    n.create_subscription(TwistStamped, '/safety/rejected_gait', rejections.append, 10)
    contacts = []
    n.create_subscription(PointStamped, '/safety/interrupted_contact', contacts.append, 10)
    state = dict(raw='clear', obstacle=None, scan_enabled=True, moving_feedback=True,
                 vx=.6, vy=0., wz=0., corridor=False)
    state['unitree'] = 'clear'
    state.update(planned=None, side_point=False,height_evidence=None,height_sweep=None,sweep_index=0,
                 crossing_start=None, spread_contact=False)

    def unitree_clouds(stamp):
        if state['unitree'] == 'missing': return
        stamp.sec -= 1309820  # The field device has a progressing offset clock.
        rng = np.random.default_rng(10)
        body = rng.uniform([1., -.5, -.3], [3., .5, .8], (100,3))
        if state['unitree'] == 'near': body[0] = [.43, .02, -.1]
        if state['unitree'] == 'outside_turn': body[0] = [.55, .02, -.1]
        raw = (body-TRANSLATION) @ np.linalg.inv(ROTATION.T)
        for publisher, points, frame in ((unitree_raw_pub, raw, 'utlidar_lidar'),
                                        (unitree_body_pub, body, 'base_link')):
            a = np.zeros(len(points), dtype=np.dtype({'names':['x','y','z','ring','time'],
                'formats':['<f4']*3+['<u2','<f4'], 'offsets':[0,4,8,20,24], 'itemsize':32}))
            for i,k in enumerate(('x','y','z')): a[k] = points[:,i]
            a['time'] = np.arange(len(points), dtype=np.float32)*.0001
            # The factory body output omits the close return; raw still stops.
            if frame == 'base_link' and state['unitree'] in ('near','outside_turn'): a = a[1:]
            if state['unitree'] == 'bad_transform' and frame == 'base_link': a['x'] += .02
            message = PointCloud2(); message.header.frame_id = frame; message.header.stamp = stamp
            message.height, message.width, message.point_step = 1, len(a), 32
            message.row_step = len(a)*32
            message.fields = [PointField(name=k,offset=o,datatype=4 if k=='ring' else 7,count=1)
                              for k,o in [('x',0),('y',4),('z',8),('ring',20),('time',24)]]
            message.data = array('B',a.tobytes()); publisher.publish(message)

    def send():
        odom = Odometry(); odom.header.frame_id = 'odom'; odom.child_frame_id = 'base_link'
        odom.header.stamp = n.get_clock().now().to_msg(); odom.pose.pose.orientation.w = 1.
        odom.twist.twist.linear.x = state.get('measured_vx', 0.)
        odom.twist.twist.angular.z = state.get('measured_wz', 0.)
        odom_pub.publish(odom)
        unitree_clouds(n.get_clock().now().to_msg())
        stamp = n.get_clock().now().to_msg()
        if state['raw'] != 'missing':
            points = [[2., 0., 0.], [2., .05, .1], [2., -.05, -.1]]
            if state['raw'] == 'zero': points = [[0., 0., 0.]]*20
            if state['raw'] == 'near': points.append([.03, 0., 0.])
            raw = PointCloud2();raw.header.frame_id = 'livox_frame';raw.header.stamp = stamp
            raw.height, raw.width, raw.point_step = 1, len(points), 12
            raw.row_step = raw.width*12
            raw.fields = [PointField(name=k, offset=i*4, datatype=7, count=1) for i,k in enumerate(('x','y','z'))]
            raw.data = array('B', np.asarray(points, dtype='<f4').tobytes());raw_pub.publish(raw)
        if state['scan_enabled']:
            scan = LaserScan();scan.header.frame_id = 'base_link';scan.header.stamp = odom.header.stamp
            scan.angle_min, scan.angle_max, scan.angle_increment = -1., 1., .01
            scan.range_min, scan.range_max = .05, 5.5
            scan.ranges = [math.inf]*201
            if state['corridor']:
                for i in (100-wall_bin, 100+wall_bin):scan.ranges[i] = wall_range
            if state['obstacle'] is not None:scan.ranges[100] = state['obstacle']
            if state['height_evidence'] is not None:
                scan.intensities=[math.nan]*201
                scan.intensities[100]=state['height_evidence']
            if state['height_sweep'] is not None:
                index=state['sweep_index'];state['sweep_index']+=1
                if state['height_sweep']=='static_layers':
                    index%=6
                    scan.ranges[100]=1.8-.10*index
                    scan.intensities[100]=.2+.15*index
                else:
                    scan.ranges[100]=max(.60,1.8-.15*index)
            if state['side_point']:
                index=round((math.atan2(.3,.55)+1.)/.01)
                scan.ranges[index]=math.hypot(.55,.3)
            if state.get('passing_side'):
                scan.ranges[190] = (half_width + .40) / math.sin(.90)
            if state.get('turn_post'):
                gap = state.get('post_gap', .367)
                scan.ranges[100 + 10*state['turn_post']] = (front + gap) / math.cos(.10)
                if state.get('one_scan'):
                    state['turn_post'] = 0
            if state['spread_contact']:
                scan.intensities = [math.nan]*201
                scan.intensities[100] = .15
                for index in range(98,103):
                    scan.ranges[index] = front - .04
            if state['crossing_start'] is not None:
                scan.header.stamp = odom.header.stamp
                scan.intensities = [math.nan]*201
                y = .90 - .9*(time.monotonic()-state['crossing_start'])
                for offset in (-.08,-.04,0.,.04,.08):
                    index = round((math.atan2(y+offset,.86)+1.)/.01)
                    if 0 <= index < len(scan.ranges):
                        scan.ranges[index] = math.hypot(.86,y+offset)
                        scan.intensities[index] = .55
            scan_pub.publish(scan)
        footprint = PolygonStamped();footprint.header.frame_id = 'base_link';footprint.header.stamp = stamp
        footprint.polygon.points = [Point32(x=0., y=0.) for _ in range(4)]
        footprint_pub.publish(footprint)
        command = Twist();command.linear.x = state['vx'];command.linear.y = state['vy']
        command.angular.z = state['wz'];command_pub.publish(command)
        if state['planned'] is not None:
            intended=Twist();intended.linear.x,intended.angular.z=state['planned']
            planned_pub.publish(intended)
        sport = SportModeState();sport.velocity[0] = .3 if state['moving_feedback'] else 0.
        sport_pub.publish(sport)

    n.create_timer(.05, send)

    def until(predicate, timeout=3.):
        deadline = time.monotonic()+timeout
        while time.monotonic()<deadline:
            rclpy.spin_once(n, timeout_sec=.005)
            if predicate():return
        raise AssertionError({'last_output': samples[-5:], 'diagnostic': diagnostics[-1:]})

    def spin(seconds):
        deadline = time.monotonic()+seconds
        while time.monotonic()<deadline:rclpy.spin_once(n, timeout_sec=.005)

    def ready():
        until(lambda: samples and samples[-1][1] > .4, 4.)

    results = {}
    def stopped(name, deadline=.15):
        began = time.monotonic()
        until(lambda: samples and samples[-1][0] >= began and samples[-1][1] == 0., deadline)
        stopped_at = time.monotonic()
        results[name] = round(stopped_at-began, 4)
        spin(.2)
        assert all(v == 0. for t,v in samples if t > stopped_at), (name, samples[-10:])

    try:
        gate = root/'ros2_ws/src/go2_lio_navigation/scripts/scan_safety_gate.py'
        base = root/'ros2_ws/install/go2_core/lib/go2_core/go2_base'
        if '--near-monitor-only' in sys.argv:
            children.append(subprocess.Popen([
                '/usr/bin/python3', str(gate), '--ros-args', '-p', 'memory_required:=false',
                '-p', 'lidar_source:=unitree', '-p', 'unitree_near_monitor_only:=true',
                '--log-level', 'warn'], start_new_session=True))
            state.update(unitree='near', planned=(.6, 0.))
            ready()
            until(lambda: diagnostics and diagnostics[-1]['unitree_near_returns'] > 0)
            assert diagnostics[-1]['unitree_policy'] == 'monitor_only'
            assert not diagnostics[-1]['unitree_near_braking']
            # Hold the same side return while changing only measured gait
            # and requested steering. Verify the actual guarded command too.
            state.update(passing_side=True, vx=.90, planned=(.90, 0.))
            # At rest the point is ahead of the front corner. Once moving,
            # the preview includes the closest point alongside the body.
            ahead = max(0., (half_width + .40) / math.tan(.90) - front)
            rest_limit = .80 + .5 * (math.hypot(.40, ahead) - .35)
            until(lambda: abs(diagnostics[-1]['soft_caution_target'][0]-rest_limit)<.002)
            state.update(measured_vx=.60)
            until(lambda: diagnostics[-1]['soft_caution_target'][0] >= .899 and
                  diagnostics[-1]['output'][0] >= .895 and samples[-1][1] >= .895)
            state.update(wz=.30)
            until(lambda: abs(diagnostics[-1]['soft_caution_target'][0]-.825)<.002)
            print('PASS 40 cm side clearance permits 0.90 m/s only during straight walking')
            # A post on the inside edge of the scan briefly interrupts a
            # turn away from it. Check the actual 50 Hz output, not just the
            # diagnostic. The second trial holds the post in the same place.
            for side in (-1, 1):
                yaw = -.17*side
                state.update(passing_side=False, measured_vx=.30, measured_wz=yaw, vx=.55, wz=yaw,
                             planned=(.55, yaw), turn_post=0, post_gap=.367)
                until(lambda: samples[-1][1] > .50 and abs(turns[-1][1]-yaw) < .01)
                spin(.25)
                began = time.monotonic()
                initial = len(contacts)
                state.update(turn_post=side, one_scan=True)
                until(lambda: len(contacts) > initial and
                      any(t >= began and 0. < v < .22 for t,v in samples), .4)
                spin(.18)
                assert all(v > 0. for t,v in samples if t >= began), samples[-20:]
                assert len(contacts) == initial + 1 and contacts[-1].point.y*side > .04
                until(lambda: samples[-1][1] > .50)
                spin(.25)
                state.update(turn_post=side, one_scan=False)
                until(lambda: diagnostics[-1].get('away_turn_transition'), .4)
                until(lambda: samples[-1][1] == 0., .25)
                stopped_index = len(samples) - 1
                spin(.15)
                assert all(v == 0. for _,v in samples[stopped_index:]), samples[-20:]
                assert not diagnostics[-1]['startup_allowed'], diagnostics[-1]
                # One centimetre farther out the full plan can be feasible
                # momentarily on a fresh frame. Require sustained clearance
                # before any movement, regardless of the startup diagnostic.
                state['post_gap'] = .377
                spin(.25)
                assert all(v == 0. for _,v in samples[stopped_index:]), samples[-20:]
                state['turn_post'] = 0
            print('PASS both away turns retain one reduced sample and stop on persistent contact')
            state.update(passing_side=False, measured_vx=0., measured_wz=0.,
                         vx=.6, wz=0., planned=(.6, 0.))
            ready()
            state.update(obstacle=front-.02)
            stopped('scan_inside_body')
            state.update(obstacle=None)
            ready()
            state.update(unitree='missing')
            stopped('raw_loss', .32)
            state.update(unitree='near')
            ready()
            state.update(scan_enabled=False)
            stopped('scan_loss', .35)
            print('PASS native monitor trial retains body, scan and sensor health stops', results)
            return
        for args in [
            ['/usr/bin/python3', str(gate), '--ros-args', '-p', 'memory_required:=false',
             '-p', 'unitree_near_required:=true', '--log-level', 'warn'],
            [str(base), '--ros-args', '-p', 'odom_source:=none', '-p', 'cmd_vel_topic:=/cmd_vel_guarded', '--log-level', 'error'],
        ]:
            children.append(subprocess.Popen(args, start_new_session=True))
        ready()
        # A live front return outside the complete turning sweep must not
        # force repeated obstacle/health recovery while the controller pivots.
        state.update(unitree='outside_turn', vx=0., wz=.70)
        until(lambda: diagnostics and abs(diagnostics[-1]['output'][1]) > .60, 3.)
        spin(.35)
        assert diagnostics[-1]['unitree_braking_scale'] == 1., diagnostics[-1]
        results['unitree_front_return_safe_turn'] = True
        state['obstacle'] = front - .02
        until(lambda: diagnostics and diagnostics[-1]['stop_reason'] == 'occupied_footprint')
        until(lambda: turns and turns[-1][1] == 0.)
        hold_started = time.monotonic()
        state['obstacle'] = None
        until(lambda: diagnostics[-1]['stop_reason'] == 'turn_recovery_wait')
        state['obstacle'] = front - .02
        until(lambda: diagnostics[-1]['stop_reason'] == 'occupied_footprint')
        assert all(yaw == 0. for t, yaw in turns if t >= hold_started), turns[-10:]
        state['obstacle'] = None
        until(lambda: turns and turns[-1][1] > .60)
        results['turn_resumes_after_continuous_clearance'] = True
        # Both returns are outside the entire pivot circle. An incoming
        # return vetoes the recovery arc after the static checks have passed.
        state.update(obstacle=front+.27, height_evidence=.22)
        spin(.14)
        state.update(obstacle=front+.15)
        until(lambda: diagnostics[-1]['stop_reason'] == 'recovery_arc_blocked', .5)
        until(lambda: turns[-1][1] == 0., .2)
        held = time.monotonic()
        for _ in range(3):
            state.update(obstacle=front+.27)
            until(lambda: diagnostics[-1]['stop_reason'] == 'turn_recovery_wait', .35)
            state.update(obstacle=front+.15)
            until(lambda: diagnostics[-1]['stop_reason'] == 'recovery_arc_blocked', .35)
        assert all(w == 0. for t,w in turns if t >= held), turns[-16:]
        state.update(obstacle=None, height_evidence=None)
        until(lambda: turns[-1][1] > .60, 1.5)
        results['pivot_rechecks_moving_contact_before_restart'] = True
        state.update(unitree='clear',vx=.6,wz=0.)
        ready()
        # Straight travel in a 50 cm corridor is feasible, while turning the
        # long rectangular body into its walls remains forbidden.
        state.update(corridor=True,vx=.3,wz=0.)
        until(lambda: samples and samples[-1][1] > .22, 3.)
        results['narrow_corridor_translation'] = True
        state.update(vx=0.,wz=.70)
        spin(.45)
        # A small pivot can be safe; the long body cannot execute an entire
        # quarter turn here. Check the permitted braking arc, not a blanket ban.
        angular = diagnostics[-1]['output'][1]
        assert abs(angular) < .60, diagnostics[-1]
        from turn_clearance import turn_is_clear, braking_horizon
        walls = [(wall_range*math.cos(a), wall_range*math.sin(a))
                 for a in (-wall_bin*.01, wall_bin*.01)]
        assert turn_is_clear(walls,0.,0.,angular,max(front,rear),half_width,
                             braking_horizon(0.,0.,angular,diagnostics[-1]['scan_age']))
        results['narrow_corridor_turn_braking_arc_safe'] = True
        state.update(corridor=False,vx=.6,wz=0.)
        ready()
        # Field transition: controller requests a pure turn while the
        # smoother still carries sub-gait forward velocity. Keep an existing
        # safe turn only. Never convert a hard contact into a pivot.
        state.update(side_point=True, vx=0., wz=1.258, planned=(0.,1.258))
        until(lambda: turns[-1][1] > .5)
        state.update(vx=.168, wz=1.343)
        until(lambda: diagnostics[-1].get('pivot_handoff'), 2.)
        assert diagnostics[-1]['output'][0] == 0. and 0. < diagnostics[-1]['output'][1] <= 1.258
        state.update(spread_contact=True)
        until(lambda: samples[-1][1]==0. and turns[-1][1]==0., .25)
        state.update(spread_contact=False, planned=(0.,-1.258))
        spin(.25)
        assert not diagnostics[-1]['pivot_handoff'] and turns[-1][1]==0.
        results['checked_walk_to_pivot_handoff'] = True
        state.update(side_point=False,vx=.6,wz=0.,planned=None)
        ready()
        # A smoother transition can retain yaw while translation is still
        # accelerating. Caution scales that low-speed arc below the gait
        # floor, even though the fresh full straight gait is feasible.
        state.update(side_point=True,vx=.10,wz=1.4,planned=(.4,0.))
        until(lambda: diagnostics[-1].get('startup_allowed') and
              diagnostics[-1]['output'][0]>0.,2.)
        results['verified_transient_startup_moves'] = True
        # Holding that low input is never authorized as permanent crawling.
        until(lambda: diagnostics[-1]['stop_reason']=='execution_below_gait',2.)
        until(lambda: samples[-1][1]==0.,.2)
        results['startup_window_expires'] = True
        state.update(vx=.4,wz=0.,side_point=False,planned=None)
        until(lambda: samples[-1][1]>.30)
        spin(.3)
        # Missing or contradictory upstream intent cannot bypass the floor.
        state.update(side_point=True,vx=.10,wz=1.4)
        until(lambda: diagnostics[-1]['stop_reason']=='execution_below_gait')
        until(lambda: samples[-1][1]==0.,.2)
        state['planned']=(-.4,0.)
        spin(.35)
        assert samples[-1][1]==0. and not diagnostics[-1]['startup_allowed'],diagnostics[-1]
        results['stale_or_opposite_intent_stays_stopped'] = True
        assert not any(abs(abs(m.twist.linear.x)-.4)<1.e-6 for m in rejections)
        state.update(side_point=False,obstacle=front+.17,planned=(.4,0.))
        spin(.35)
        assert samples[-1][1]==0. and not diagnostics[-1]['startup_allowed'],diagnostics[-1]
        until(lambda: any(abs(m.twist.linear.x-.4)<1.e-6 for m in rejections), .7)
        assert samples[-1][1] == 0.
        results['blocked_plan_reported_during_smoother_ramp'] = True
        results['unsafe_full_intent_stays_stopped'] = True
        state.update(side_point=False,obstacle=None,vx=.6,wz=0.,planned=None)
        ready()
        state.update(vx=.24)
        spin(.3)
        # One shallow safety-limited gait dip must not create a zero pulse.
        # There is still a full checked stopping arc, and no speed is raised.
        began=time.monotonic()
        state.update(obstacle=front+.31)
        # Diagnostics and guarded velocity are independent DDS streams.
        # Require the matching velocity sample within the same transition.
        until(lambda: diagnostics[-1].get('gait_transition_allowed') and
              samples[-1][0] >= began and 0. < samples[-1][1] < .22, .3)
        state.update(vx=.3,obstacle=None)
        spin(.20)
        assert all(v>0. for t,v in samples if t>=began),samples[-20:]
        results['brief_checked_gait_dip_has_no_stop_pulse']=True
        state.update(vx=.24)
        spin(.3)
        state.update(vx=.24,obstacle=front+.31)
        until(lambda: diagnostics[-1].get('gait_transition_allowed'),.3)
        until(lambda: samples[-1][1]==0.,.25)
        spin(.15)
        assert samples[-1][1]==0.,diagnostics[-1]
        state.update(planned=(.24, 0.))
        until(lambda: any(abs(m.twist.linear.x-.24)<1.e-6 and m.header.frame_id=='base_link'
                          for m in rejections), .6)
        until(lambda: any(m.header.frame_id == 'odom' and abs(m.point.x-(front+.31)) < .001
                          for m in contacts), .6)
        stamps = [(m.header.stamp.sec, m.header.stamp.nanosec) for m in contacts]
        assert len(stamps) == len(set(stamps))
        results['interrupted_arc_hint_once_per_matched_scan'] = True
        assert samples[-1][1] == 0.
        state.update(planned=None)
        results['repeated_veto_sent_upstream_while_stopped']=True
        results['persistent_sub_gait_constraint_still_stops']=True
        state.update(vx=.6,obstacle=None)
        ready();state.update(vx=.24);spin(.3)
        state.update(vx=.24,obstacle=front+.31)
        until(lambda: diagnostics[-1].get('gait_transition_allowed'),.3)
        state.update(obstacle=front-.02)
        stopped('hard_contact_interrupts_gait_transition')
        state.update(vx=.6,obstacle=None)
        ready()
        state.update(vx=.3,height_evidence=.4,height_sweep='static_layers',sweep_index=0)
        began=time.monotonic();spin(.9)
        cruise=[v for t,v in samples if t>began+.35]
        assert cruise and min(cruise)>=.22,(cruise,diagnostics[-1])
        assert diagnostics[-1]['external_closing_speed']==0.,diagnostics[-1]
        results['different_height_layers_do_not_interrupt_cruise']=True
        state.update(height_sweep='incoming',sweep_index=0)
        until(lambda:diagnostics[-1]['external_closing_speed']>1. and
              diagnostics[-1]['output'][0]==0.,1.)
        results['same_height_incoming_surface_still_stops']=True
        state.update(height_sweep=None,height_evidence=None,vx=.6)
        ready()
        spin(.35)
        began_crossing = state['crossing_start'] = time.monotonic()
        until(lambda: diagnostics[-1].get('crossing_contact_from_scan_s') is not None, .55)
        evidence = diagnostics[-1]
        assert evidence['crossing_points'] >= 3 and evidence['external_closing_speed'] == 0., evidence
        assert abs(evidence['output'][0]-.6) < 1.e-5, evidence
        elapsed = time.monotonic()-state['crossing_start']
        assert .90-.9*elapsed-.08 > .175, elapsed
        results['crossing_notice_without_extra_speed_cap_s'] = round(elapsed,4)
        state.update(crossing_start=None)
        until(lambda: diagnostics[-1].get('crossing_points') == 0, .25)
        assert min(v for t,v in samples if t >= began_crossing) > .59
        results['withdrawn_crossing_keeps_cruise'] = True
        state.update(vx=0.)
        until(lambda: samples[-1][1] == 0., .20)
        state.update(spread_contact=True)
        until(lambda: diagnostics[-1].get('scan_bins_inside_stop_zone') == 5, .25)
        assert diagnostics[-1]['measured_inside_stop_zone'] == 1
        assert not diagnostics[-1]['hard_zone_clear']
        results['contact_evidence_after_upstream_stop'] = True
        state.update(spread_contact=False,vx=.6)
        ready()
        state['unitree'] = 'near'
        stopped('unitree_raw_near_return_filtered_by_factory')
        assert diagnostics[-1]['stop_reason'] == 'unitree_braking_arc_blocked', diagnostics[-1]
        state['unitree'] = 'clear';spin(.09)
        assert samples[-1][1] == 0., samples[-5:]
        ready()
        state['unitree'] = 'missing'
        stopped('unitree_transport_loss', .3)
        state['unitree'] = 'clear';ready()
        state['unitree'] = 'bad_transform'
        stopped('unitree_transform_mismatch', .7)
        state['unitree'] = 'clear';ready()
        state['obstacle'] = .65
        stopped('new_pedestrian_65cm')
        state['obstacle'] = None;ready()
        state['raw'] = 'near'
        stopped('near_occluder_before_projection')
        # A single recovered raw frame cannot release the stop.
        state['raw'] = 'clear';spin(.07)
        assert samples[-1][1] == 0., samples[-5:]
        ready()
        state['raw'] = 'zero'
        stopped('full_cover_zero_returns')
        state['raw'] = 'clear';ready()
        state['raw'] = 'missing'
        stopped('raw_transport_loss', .25)
        state['raw'] = 'clear';ready()
        state['scan_enabled'] = False
        stopped('projection_or_attitude_loss', .32)
        # While the fixture reports residual walking, stop RPCs are retried.
        began = time.monotonic();spin(.85)
        stops = [t for t,api in requests if t > began and api == 1003]
        assert len(stops) >= 2, requests[-10:]
        gaps = [b-a for a,b in zip(stops,stops[1:])]
        assert all(g >= .18 for g in gaps), gaps
        results['stop_retries_while_moving'] = len(stops)
        state['moving_feedback'] = False;spin(.25)
        began = time.monotonic();spin(.55)
        assert not [t for t,api in requests if t > began and api == 1003], requests[-10:]
        results['stationary_rpc_flood'] = False
        print(json.dumps({'passed': True, 'results': results}, indent=2))
    finally:
        for p in children:
            if p.poll() is None:os.killpg(p.pid, signal.SIGINT)
        for p in children:
            try:p.wait(timeout=5.)
            except subprocess.TimeoutExpired:os.killpg(p.pid, signal.SIGKILL);p.wait(timeout=3.)
        n.destroy_node();rclpy.shutdown()


if __name__ == '__main__':main()
