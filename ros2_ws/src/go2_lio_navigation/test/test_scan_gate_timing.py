"""Exercise scan callbacks interleaved with 50 Hz gate ticks, without DDS."""
import json
import math
from pathlib import Path
import sys
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
from builtin_interfaces.msg import Time
from sensor_msgs.msg import LaserScan

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import scan_safety_gate as gate


# Only the limiting endpoint and speed envelope were logged. The preceding
# steady walk and a clear next frame are explicit fixture assumptions.
# (input vx/wz, plan, odometry, caution scale, hit xy, scan age)
CASES = (
    ((.731, -.250), (.900, -.326), (.319, -.122), .770, (.701, .050), .070),
    ((.700, -.172), (.700, -.100), (.181, -.196), .835, (.732, .109), .076),
    ((.467,  .129), (.600,  .423), (.246,  .030), 1.00, (.719, -.111), .114),
)


class OfflineGate(gate.ScanSafetyGate):
    def create_subscription(self, *args, **kwargs):
        pass

    def create_timer(self, *args):
        pass

    def create_publisher(self, *args):
        return Mock()

    def get_logger(self):
        return self.logger

    def get_clock(self):
        return SimpleNamespace(now=lambda: SimpleNamespace(
            nanoseconds=round(self.now*1.e9), to_msg=lambda: Time(sec=int(self.now))))

    def declare_parameter(self, key, default):
        return SimpleNamespace(value={
            'lidar_source': 'unitree', 'unitree_near_monitor_only': True,
            'memory_required': True}.get(key, default))

    def __init__(self, case):
        self.logger = Mock()
        with patch.object(gate.Node, '__init__', lambda *args: None), patch(
                'go2_navigation.safety_geometry.configured_protection', return_value=(.30, .30, .175)):
            super().__init__()
        self.unitree_guard.reason = lambda *_: 'none'
        self.unitree_guard.geometry = lambda *_: []
        self.memory_supported = self.footprint_supported = True
        self.ego_frame = self.memory_frame = 'odom_lio'
        self.ego_pose = (0., 0., 0.)
        cmd, plan, measured, cap, self.hit, self.age = case
        self.ego_velocity = (measured[0], 0., measured[1])
        self.command.linear.x = .4
        self.command.angular.z = math.copysign(.12, cmd[1])
        self.planned_command.linear.x, self.planned_command.angular.z = plan
        self.caution_envelope.update = lambda *_: (cap*cmd[0], 1.55)
        for i in range(-12, 0):
            self.tick(i*.02, [] if i % 3 == 0 else None)
        assert self.gait_transition.armed
        self.command.linear.x, self.command.angular.z = cmd

    def tick(self, t, points=None, height=math.nan):
        self.now = 100. + t
        self.command_received = self.planned_received = self.now
        self.last_diagnostic = -math.inf
        with patch.object(gate, 'time', SimpleNamespace(
                monotonic=lambda: self.now, perf_counter=time.perf_counter)):
            if points is None:
                self.step()
            else:
                self.ego_received = self.footprint_received = self.memory_received = self.now
                self.ego_stamp = self.footprint_stamp = self.memory_stamp = self.now-self.age
                self.pose_history.append((self.ego_stamp, self.ego_pose))
                scan = LaserScan()
                scan.header.frame_id = 'base_link'
                sec, ns = divmod(round(self.ego_stamp*1.e9), 10**9)
                scan.header.stamp = Time(sec=sec, nanosec=ns)
                scan.angle_min, scan.angle_increment = -.5, .001
                scan.range_min, scan.range_max = .05, 5.5
                scan.ranges = [math.inf]*1001
                scan.intensities = [math.nan]*1001
                for x, y in points:
                    index = round((math.atan2(y, x)+.50)*1000)
                    scan.ranges[index] = math.hypot(x, y)
                    scan.intensities[index] = height
                self.on_scan(scan)
        diag = json.loads(self.diagnostics.publish.call_args.args[0].data)
        return self.last_sent_command[0], diag


class ScanGateTimingTests(unittest.TestCase):
    # 10:50:04.443. The limiting bin was on the inside of a right turn.
    edge = ((.456, -.153), (.462, -.162), (.340, .059), 1., (.644, -.208), .064)

    def test_alternating_single_approaching_return_never_restarts_pivot(self):
        for period in (.04, .05, 1./15., .09):
            with self.subTest(period=period):
                node = OfflineGate(self.edge)
                node.command.linear.x = node.planned_command.linear.x = 0.
                node.command.angular.z = node.planned_command.angular.z = .70
                node.ego_velocity = (0., 0., 0.)
                for i in range(12):
                    _, diag = node.tick(i*period, [(.45 if i%2 else .57, 0.)], .22)
                    node.tick(i*period+.02)
                    if not i:
                        continue
                    self.assertEqual(diag['stop_reason'],
                                     'recovery_arc_blocked' if i%2 else 'turn_recovery_wait')
                    self.assertEqual(node.last_sent_command, (0., 0., 0.))
                for i in range(12, 19):
                    node.tick(i*period, [])
                    node.tick(i*period+.02)
                self.assertGreater(node.last_sent_command[2], 0.)

    def test_one_inside_edge_can_coast_straight_without_increasing_speed(self):
        node = OfflineGate(self.edge)
        for ms in (0, 20, 40, 60):
            speed, diag = node.tick(ms/1000., [node.hit] if not ms else None)
            self.assertGreater(speed, 0., diag)
            self.assertEqual(node.last_sent_command[2], 0.)
            self.assertLessEqual(speed, .456*(diag['approach_braking_scale']+.00051))
        self.assertEqual(node.contact_pub.publish.call_count, 1)
        self.assertEqual(node.tick(.07, [node.hit])[0], 0.)

    def test_inside_edge_cannot_override_another_hazard_or_start_walking(self):
        for hazard in ('memory', 'lost', 'motion', 'passing', 'toward', 'stopped', 'late', 'front'):
            with self.subTest(hazard=hazard):
                node = OfflineGate(self.edge)
                if hazard == 'toward':
                    node.ego_velocity = (.34, 0., -.1)
                if hazard == 'stopped':
                    node.gait_transition.reset()
                speed, _ = node.tick(0., [node.hit])
                if hazard in ('toward', 'stopped'):
                    self.assertEqual(speed, 0.)
                    continue
                if hazard == 'memory':
                    node.memory_xy = np.array([[.53, .17]])
                if hazard == 'lost':
                    node.memory_supported = False
                if hazard == 'motion':
                    node.approach.points = [(.58, 0.)]
                    node.approach.distance = .58
                    node.approach.closing, node.approach.rates = 2., [2.]
                if hazard == 'passing':
                    node.approach.closing, node.approach.rates = 2., [2.]
                    self.assertFalse(node.tick(.02)[1]['straight_transition'])
                    continue
                points = [(.25,0.)] if hazard == 'front' else None
                self.assertEqual(node.tick(.08 if hazard == 'late' else .02, points)[0], 0.)

    def test_one_observation_across_all_control_phases(self):
        for case in CASES:
            for phase in range(20):
                with self.subTest(hit=case[4], phase_ms=phase):
                    node = OfflineGate(case)
                    speed, diag = node.tick(0., [node.hit])
                    self.assertTrue(diag['away_turn_transition'])
                    self.assertGreater(speed, 0.)
                    for ms in range(phase or 20, 67, 20):
                        speed2, diag = node.tick(ms/1000.)
                        self.assertGreater(speed2, 0., diag)
                        self.assertLessEqual(speed2, speed + 1.e-6)
                        self.assertLessEqual(speed2, case[0][0]*case[3] *
                                             (diag['approach_braking_scale'] + .00051))
                        self.assertFalse(diag['startup_allowed'])
                        speed = speed2
                    self.assertEqual(node.contact_pub.publish.call_count, 1)
                    node.tick(1./15., [])
                    self.assertGreater(node.tick(.08)[0], 0.)
                    self.assertEqual(node.stop_pulses, 0)

    def test_new_hazard_or_lost_evidence_interrupts_the_same_scan(self):
        for failure in ('memory', 'approaching', 'reversal', 'scan', 'odom', 'brake', 'lost'):
            with self.subTest(failure=failure):
                node = OfflineGate(CASES[0])
                self.assertTrue(node.tick(0., [node.hit])[1]['away_turn_transition'])
                points = None
                if failure == 'memory':
                    node.memory_xy = np.array([[.20, 0.]])
                elif failure == 'approaching':
                    node.approach.closing = 1.
                    node.approach.rates = [1.]
                elif failure == 'reversal':
                    node.planned_command.angular.z = .3
                elif failure == 'scan':
                    points = [(.28, 0.)]
                elif failure == 'odom':
                    node.ego_received -= .50
                elif failure == 'brake':
                    node.ego_velocity = (.90, 0., -.12)
                elif failure == 'lost':
                    node.memory_supported = False
                speed, diag = node.tick(.02, points)
                self.assertEqual(speed, 0., diag)
                self.assertFalse(diag['away_turn_transition'])

    def test_control_ticks_cannot_renew_scan_or_start_a_second_dip(self):
        node = OfflineGate(CASES[2])
        self.assertTrue(node.tick(0., [node.hit])[1]['away_turn_transition'])
        for ms in (20, 40, 60):
            self.assertGreater(node.tick(ms/1000.)[0], 0.)
        self.assertEqual(node.tick(.08)[0], 0.)
        self.assertFalse(node.away_scan)
        node = OfflineGate(CASES[0])
        node.tick(0., [node.hit])
        self.assertGreater(node.tick(.064)[0], 0.)
        self.assertEqual(node.tick(.065)[0], 0.)
