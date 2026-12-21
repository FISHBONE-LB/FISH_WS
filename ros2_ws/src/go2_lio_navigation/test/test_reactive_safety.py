"""Exercise moving hazards and smooth recovery without any robot endpoint."""

import importlib.util
import math
from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from turn_clearance import braking_horizon, braking_speed_scale, turn_is_clear

spec = importlib.util.spec_from_file_location(
    'reactive_safety', Path(__file__).resolve().parents[1] / 'scripts/reactive_safety.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class CrossingTests(unittest.TestCase):
    def setUp(self):
        self.guard = module.ClosingApproach(.38)

    def observe(self, i, y, x=.86, pose=(0.,0.,0.), height=.55, extra=()):
        world = [(x,y+offset) for offset in (-.08,-.04,0.,.04,.08)] + list(extra)
        px,py,yaw = pose or (0.,0.,0.)
        c,s = math.cos(yaw),math.sin(yaw)
        points = [(c*(wx-px)+s*(wy-py),-s*(wx-px)+c*(wy-py)) for wx,wy in world]
        self.guard.observe(points, 10.+i/15, ego_pose=pose,
                           point_heights=[height]*len(points))

    def test_crossing_is_advisory_until_actual_returns_enter_path(self):
        for side in (-1.,1.):
            for i in range(3):
                self.observe(i,side*(.70-.06*i))
                if i<2:
                    self.assertFalse(self.guard.crossing.points)
            self.assertGreater(min(abs(y) for x,y in self.guard.points),.49)
            self.assertEqual(self.guard.closing,0.)
            now = 10.+2/15
            self.assertEqual(self.guard.scale(.6,now,path_half_width=.175),1.)
            self.assertEqual(self.guard.braking_scale(.6,0.,0.,now,.38,.175),1.)
            self.assertTrue(math.isfinite(self.guard.crossing.contact(.6,0.,0.,.38,.175,.9)))
            motion = self.guard.crossing.world_motion
            np.testing.assert_allclose(motion[:,3], -.9*side, atol=1.e-5)

    def test_static_surface_under_ego_translation_and_turn_does_not_cross(self):
        for i in range(7):
            self.observe(i,.75,pose=(.03*i,.01*i,.06*i))
            self.assertFalse(self.guard.crossing.points)
        for i in range(3):
            self.observe(i,.70-.06*i,pose=(.025*i,.01*i,.02*i))
        self.assertTrue(self.guard.crossing.points)
        np.testing.assert_allclose(self.guard.crossing.world_motion[:,0],.86,atol=1.e-5)
        np.testing.assert_allclose(self.guard.crossing.world_motion[:,3],-.9,atol=1.e-5)

    def test_crossing_keeps_original_approach_curve_including_near_obstacles(self):
        for i in range(14):
            self.observe(i,.90-.06*i)
            baseline = module.ClosingApproach(.38)
            baseline.observe(self.guard.points,10.+i/15)
            now = 10.+i/15+.06
            scale = self.guard.scale(.6,now,path_half_width=.175)
            self.assertEqual(scale,baseline.scale(.6,now,path_half_width=.175))
            if i < 11:
                self.assertEqual(scale,1.)
            else:
                self.assertLess(scale,1.)

    def test_moving_away_parallel_and_time_separated_objects_do_not_slow(self):
        for i in range(3):
            self.observe(i,.46+.06*i)
        self.assertFalse(self.guard.crossing.points)
        for i in range(3):
            self.observe(i,.60,x=.75+.05*i)
        self.assertFalse(self.guard.crossing.points)
        for i in range(3):
            self.observe(i,.50-.12*i,x=.90)
        self.assertTrue(self.guard.crossing.points)
        self.assertEqual(self.guard.scale(.6,10.15,path_half_width=.175),1.)

    def test_ambiguous_matches_and_different_height_layers_cannot_vote(self):
        for i in range(3):
            self.observe(i,.70-.06*i,height=.25+.13*i)
        self.assertFalse(self.guard.crossing.points)
        for i in range(3):
            self.observe(i,.70-.06*i,height=math.nan)
        self.assertFalse(self.guard.crossing.points)
        for i in range(3):
            self.observe(i,.70-.06*i,extra=[(.99,.70-.06*i+y) for y in (-.08,0.,.08)])
        self.assertFalse(self.guard.crossing.points)

    def test_history_resets_on_loss_gap_replay_or_pose_jump(self):
        for i, pose in ((3,None),(6,(0.,0.,0.)),(2,(0.,0.,0.)),(3,(.3,0.,0.))):
            for j in range(3):
                self.observe(j,.70-.06*j)
            self.assertTrue(self.guard.crossing.points)
            self.observe(i,.52,pose=pose)
            self.assertFalse(self.guard.crossing.points)
        self.guard.observe([],10.5,ego_pose=(0.,0.,0.),point_heights=[])
        self.assertFalse(self.guard.crossing.segments)
        self.assertEqual(self.guard.scale(.6,10.5,path_half_width=.175),1.)

    def test_prediction_respects_curvature_and_slower_contact(self):
        for i in range(3):
            self.observe(i,.85-.06*i,x=.76)
        crossing = self.guard.crossing
        self.assertTrue(math.isfinite(crossing.contact(.6,0.,.65,.38,.175,.90)))
        self.assertTrue(math.isinf(crossing.contact(.6,0.,-1.2,.38,.175,.90)))
        # During a pivot the nose can meet an object previously off the arc.
        for i in range(3):
            self.observe(i,.77-.06*i,x=.34)
        self.assertTrue(math.isfinite(crossing.contact(0.,0.,1.2,.38,.175,.90)))


class ReactiveSafetyTests(unittest.TestCase):
    def test_pivot_does_not_pair_two_reobserved_static_edges(self):
        # Model a missed near edge while both stationary edges are seen
        # before and after the miss. Their separation / dt is 4.395 m/s.
        def pivot(*, near=True, far=True, missing_pose=False, height=.25):
            guard = module.ClosingApproach(.30)
            for i in range(4):
                yaw = (i-3)*.05
                c, s = math.cos(yaw), math.sin(yaw)
                points = []
                if i < 3 or far:
                    points.append((.853, .01))
                if (near and i < 2) or i == 3:
                    points.append((.56, .02))
                points = [(c*x+s*y, -s*x+c*y) for x, y in points]
                pose = None if missing_pose and i == 1 else (0., 0., yaw)
                guard.observe(points, 10.+i/15, (0.,0.,.75), pose,
                              [height if i < 2 else .25]*len(points))
            return guard

        guard = pivot()
        self.assertEqual(guard.closing, 0.)
        self.assertEqual(guard.braking_scale(0.,0.,.75,10.26,.30,.175), 1.)
        self.assertLess(guard.scale(.5,10.26,path_half_width=.175), 1.)
        for options in (dict(near=False), dict(far=False), dict(missing_pose=True),
                        dict(height=.45)):
            with self.subTest(options=options):
                guard = pivot(**options)
                self.assertGreater(guard.closing, 4.)
                self.assertEqual(guard.braking_scale(0.,0.,.75,10.26,.30,.175), 0.)

    def test_side_pass_field_samples_keep_the_exact_reduced_speed(self):
        # Dec 17, 21:15:22. Reconstruct the two limiting endpoints, not
        # the rest of the scene (the field log has no complete point cloud).
        for vx, yaw, cap, x, y, age, plan, measured, expected in (
                (.731, -.250, .770, .701, .050, .070, (.900, 0., -.326), (.319, 0., -.122), .209),
                (.700, -.172, .835, .732, .109, .076, (.700, 0., -.100), (.181, 0., -.196), .215)):
            requested = (vx*cap, 0., yaw*cap)
            guard = module.ClosingApproach(.30)
            guard.observe([(x, y)], 0.)
            ratio = guard.scale(requested[0], age, 0., requested[2], .175)
            speed = ratio*requested[0]
            self.assertAlmostEqual(speed, expected, delta=.001)
            self.assertLess(ratio, .75)
            self.assertEqual(braking_speed_scale(guard.points, *requested, .30, .175, age), 1.)
            self.assertEqual(guard.braking_scale(speed, 0., ratio*requested[2],
                                                 age, .30, .175), 1.)
            window = module.GaitTransitionWindow()
            for t in np.arange(0., .20, .02):
                window.eligible(.4, t, True, .4)
            allow = window.turning_away(speed, y, requested, plan, (.4, 0., -.1), measured)
            self.assertTrue(window.eligible(speed, .20, allow, .4))
            self.assertTrue(window.eligible(speed, .26, allow, speed))
            self.assertFalse(window.eligible(speed, .33, allow, speed))

    def test_s_bend_preserves_walking_history_across_yaw_reversal(self):
        window = module.GaitTransitionWindow()
        previous = .277
        for i, speed in enumerate((.242, .258, .269, .272, .229, .241, .246, .246, .243)):
            self.assertFalse(window.eligible(speed, .02*i, True, previous, allow_dip=False))
            previous = speed
        allow = window.turning_away(.219, -.111, (.467, 0., .129), (.60, 0., .423),
                                    (.243, 0., .049), (.246, 0., .030))
        self.assertTrue(window.eligible(.219, .18, True, previous, allow_dip=allow))
        self.assertFalse(window.eligible(.219, .20, True, .219, allow_dip=False))
        self.assertFalse(window.armed)

    def test_strong_dip_requires_established_steering_away(self):
        for side in (-1., 1.):
            window = module.GaitTransitionWindow()
            turn = (.55, 0., -.17*side)
            def allowed(speed=.21, y=.07*side, requested=turn, planned=turn,
                        previous=turn, measured=turn):
                return window.turning_away(speed, y, requested, planned, previous, measured)
            self.assertFalse(allowed())
            for t in np.arange(0., .20, .02):
                window.eligible(.4, t, True, .4)
            self.assertTrue(allowed())
            self.assertFalse(allowed(speed=.19))
            self.assertFalse(allowed(y=.01*side))
            self.assertFalse(allowed(y=-.07*side))
            self.assertFalse(allowed(previous=(.4, 0., 0.)))
            self.assertFalse(allowed(measured=(.4, 0., .2*side)))
            self.assertFalse(allowed(measured=(0., 0., -.2*side)))
            self.assertFalse(allowed(requested=(.4, 0., .2*side)))
            self.assertFalse(allowed(planned=(.4, 0., .2*side)))
            self.assertFalse(allowed(planned=(.4, 0., math.nan)))
            self.assertFalse(allowed(planned=(0., 0., -.2*side)))
            self.assertTrue(window.eligible(.21, .20, allowed(), .4))
            self.assertFalse(window.eligible(.21, .22, False, .21))
            self.assertFalse(allowed())

    def test_checked_alternate_keeps_requested_curve_without_amplification(self):
        for sign in (-1.,1.):
            requested=(.40,0.,sign*.60)
            bounded=(.32,0.,sign*.36)
            curve=module.SafetyRecoveryRamp.same_arc(requested,bounded)
            np.testing.assert_allclose(curve,(.24,0.,sign*.36))
            self.assertTrue(all(abs(v)<=abs(b)+1.e-9 for v,b in zip(curve,bounded)))
        self.assertEqual(module.SafetyRecoveryRamp.same_arc((.4,0.,.7),(.2,0.,0.)),(0.,0.,0.))

    def test_exact_walking_boundary_is_checked_before_dropping_below_gait(self):
        # 0.22 m/s needs 8.19 cm, the previous step of 0.255 needs 9.99 cm.
        self.assertAlmostEqual(braking_speed_scale([(.49,0.)],.30,0.,0.,.40,.20),.22/.30)
        self.assertLess(braking_speed_scale([(.48,0.)],.30,0.,0.,.40,.20),.22/.30)
        self.assertEqual(braking_speed_scale([(.39,0.)],.30,0.,0.,.40,.20),0.)

    def test_blocked_pivot_ramp_only_reports_matching_direction(self):
        evidence=module.RejectedGaitEvidence()
        plan=(0.,0.,.9)
        self.assertFalse(evidence.observe(1.,plan,(0.,0.,.25)))
        self.assertFalse(evidence.observe(1.05,plan,(0.,0.,-.25)))
        self.assertFalse(evidence.observe(1.06,plan,(0.,0.,0.)))
        self.assertFalse(evidence.observe(1.07,plan,(.1,0.,.3)))
        self.assertTrue(evidence.observe(1.1,plan,(0.,0.,.35)))

    def test_unpublished_scan_checks_do_not_advance_or_consume_ramp(self):
        ramp = module.SafetyRecoveryRamp(1., 2.)
        ramp.apply((0., 0., 0.), 1., True)
        for t in (1.005, 1.012, 1.018):
            ramp.preview((.4, 0., .7), t, True)
        command, armed = ramp.preview((.4, 0., .7), 1.020, True)
        np.testing.assert_allclose(command, [.02, 0., .04])
        self.assertEqual(ramp.previous, (0., 0., 0.))
        ramp.commit(command, 1.020, armed)
        np.testing.assert_allclose(ramp.apply((0., 0., 0.), 1.021, True), [0., 0., 0.])

    def test_rejection_needs_distinct_scans_and_corresponding_plan(self):
        evidence = module.RejectedGaitEvidence()
        gait = (.24, 0., -.70)
        self.assertFalse(evidence.observe(1., gait, gait))
        self.assertFalse(evidence.observe(1., gait, gait))
        self.assertFalse(evidence.observe(1.07, gait, (0., 0., -.70)))
        self.assertTrue(evidence.observe(1.13, gait, gait))
        self.assertFalse(evidence.observe(2., gait, gait))

    def test_reject_ramp_only_if_full_plan_also_fails_on_distinct_scans(self):
        evidence = module.RejectedGaitEvidence()
        plan, ramp = (.4, 0., 0.), (.1, 0., 1.4)
        self.assertFalse(evidence.observe(1., plan, ramp))
        self.assertFalse(evidence.observe(1.1, plan, ramp, plan_blocked=True))
        self.assertFalse(evidence.observe(1.1, plan, ramp, plan_blocked=True))
        self.assertFalse(evidence.observe(1.15, plan, (-.1,0.,0.), plan_blocked=True))
        self.assertFalse(evidence.observe(1.16, plan, ramp))
        self.assertTrue(evidence.observe(1.2, plan, ramp, plan_blocked=True))

    def test_field_interruptions_match_only_independently_blocked_forward_plans(self):
        stops = [(1.856439, (.7, 0., 0.), (.272, 0., -.080)),
                 (2.050918, (.7, 0., .141), (.442, 0., 0.)),
                 (2.505156, (.7, 0., 0.), (.7, 0., 0.))]
        evidence = module.RejectedGaitEvidence()
        self.assertEqual([evidence.observe(*row, plan_blocked=True) for row in stops],
                         [False, True, False])
        evidence = module.RejectedGaitEvidence()
        self.assertFalse(evidence.observe(*stops[0], plan_blocked=True))
        self.assertFalse(evidence.observe(*stops[1]))  # New plan already clears the post.
        self.assertFalse(evidence.observe(*stops[2]))
        for yaw, next_yaw in ((0., .3), (-.07, .07), (.5, .64)):
            evidence = module.RejectedGaitEvidence()
            first, second = (.7, 0., yaw), (.7, 0., next_yaw)
            self.assertFalse(evidence.observe(1., first, first))
            self.assertFalse(evidence.observe(1.1, second, second))

    def test_checked_gait_dip_is_bounded_and_cannot_rearm_on_chatter(self):
        window=module.GaitTransitionWindow()
        for t in np.arange(0.,.22,.02):
            self.assertFalse(window.eligible(.3,float(t),True,.3))
        self.assertTrue(window.eligible(.20,.22,True,.3))
        self.assertTrue(window.eligible(.19,.28,True,.20))
        self.assertFalse(window.eligible(.23,.30,True,.19))
        self.assertFalse(window.eligible(.19,.35,True,.23))
        # A sustained recovery is required before another short dip.
        for t in (.36,.38,.40,.42,.44,.46,.48):window.eligible(.3,t,True,.3)
        self.assertTrue(window.eligible(.20,.50,True,.3))
        self.assertFalse(window.eligible(.20,.52,False,.20))
        self.assertFalse(window.eligible(.20,.54,True,.20))
        for t in (.56,.58,.60,.62,.64,.66,.68):window.eligible(.3,t,True,.3)
        self.assertFalse(window.eligible(.13,.70,True,.3))
        self.assertFalse(window.eligible(.20,.72,True,.13))

    def test_gait_transition_requires_actual_walking_and_fresh_continuous_checks(self):
        window=module.GaitTransitionWindow()
        for t in np.arange(0.,.22,.02):window.eligible(.3,float(t),True,.1)
        self.assertFalse(window.eligible(.20,.22,True,.1))
        for t in np.arange(.24,.40,.02):window.eligible(.3,float(t),True,.3)
        self.assertFalse(window.eligible(.20,.60,True,.3))
        for t in np.arange(.62,.80,.02):window.eligible(.3,float(t),True,.3)
        self.assertFalse(window.eligible(0.,.80,True,.3))
        self.assertFalse(window.eligible(.20,.82,True,0.))

    def test_floor_visibility_uses_only_measured_free_bins_from_one_scan(self):
        from types import SimpleNamespace
        scan=SimpleNamespace(header=SimpleNamespace(frame_id='base_link'),angle_min=-math.pi,
                             angle_increment=math.pi/90.,range_min=.1,range_max=5.,
                             ranges=[math.inf]*181,intensities=[-2.]*181)
        rays=module.measured_floor_rays(scan)
        self.assertTrue(module.reverse_space_observed(rays,.38,.175,.6))
        scan.ranges=[1.]*181  # Obstacle height metadata is never floor clearance.
        self.assertFalse(module.measured_floor_rays(scan))
        scan.ranges=[math.nan]*181
        self.assertFalse(module.measured_floor_rays(scan))
        scan.ranges=[math.inf]*181;scan.intensities=[2.]*181
        self.assertFalse(module.measured_floor_rays(scan))
        scan.intensities=[-10.]*181
        self.assertFalse(module.measured_floor_rays(scan))
        scan.intensities=[-2.]
        self.assertFalse(module.measured_floor_rays(scan))
        scan.intensities=[-2.]*181;scan.header.frame_id='wrong'
        self.assertFalse(module.measured_floor_rays(scan))

    def test_reverse_requires_broad_finite_rear_observation(self):
        points=[(-2.,2.*math.tan(-.7+i*.02)) for i in range(71)]
        self.assertTrue(module.reverse_space_observed(points,.38,.175,.8))
        self.assertFalse(module.reverse_space_observed([],.38,.175))
        self.assertFalse(module.reverse_space_observed([(-2.,0.)],.38,.175))
        self.assertFalse(module.reverse_space_observed([(float('inf'),0.)],.38,.175))
        missing=[p for p in points if abs(math.atan2(p[1],-p[0]))>=.15]
        self.assertFalse(module.reverse_space_observed(missing,.38,.175))
        near=[(x*.3,y*.3) for x,y in points]
        self.assertTrue(module.reverse_space_observed(near,.38,.175,.15))
        self.assertFalse(module.reverse_space_observed(near,.38,.175,.8))

    def test_scan_contact_trace_reports_original_index_and_preserves_scale(self):
        guard = module.ClosingApproach(.30)
        guard.observe([(4., 0.), (.35, .24), (.76, 0.), (.61, .08)], 10.,
                      point_heights=[.55, .36, .21, .162])
        trace = []
        scale = guard.scale(.4, 10.1, path_half_width=.175, first_hit=trace)
        self.assertEqual(scale, guard.scale(.4, 10.1, path_half_width=.175))
        self.assertTrue(0. < scale < 1.)
        self.assertEqual(trace[0][0], 3)
        self.assertAlmostEqual(trace[0][1], scale*guard.horizon + .30)
        trace.clear()
        self.assertEqual(guard.scale(.1, 10.1, path_half_width=.175, first_hit=trace), 1.)
        self.assertFalse(trace)

    def test_different_height_static_returns_do_not_become_an_incoming_face(self):
        guard=module.ClosingApproach()
        for i,height in enumerate((.8,.45,.15)):
            points=[(1.8-.13*i,y) for y in (-.08,-.04,0.,.04,.08)]
            guard.observe(points,10.+i/15,point_heights=[height]*len(points))
        self.assertEqual(guard.closing,0.)
        self.assertEqual(guard.scale(.18,10.15),1.)

    def test_same_height_incoming_face_and_thin_return_still_brake(self):
        guard=module.ClosingApproach()
        for i in range(3):
            points=[(1.8-.13*i,y) for y in (-.08,-.04,0.,.04,.08)]
            guard.observe(points,10.+i/15,point_heights=[.45]*len(points))
        self.assertGreater(guard.closing,1.)
        self.assertLess(guard.scale(.45,10.15),.35)
        guard=module.ClosingApproach()
        guard.observe([(.9,0.)],10.,point_heights=[.4])
        guard.observe([(.66,0.)],10.1,point_heights=[.4])
        self.assertEqual(guard.braking_scale(.18,0.,0.,10.12,.51,.33),0.)

    def test_generated_scan_bins_cannot_supply_measured_approach(self):
        guard=module.ClosingApproach()
        for i in range(3):
            guard.observe([(1.8-.13*i,0.)],10.+i/15,point_heights=[float('nan')])
        self.assertEqual(guard.closing,0.)
        self.assertLess(braking_speed_scale([(.55,0.)],.6,0.,0.,.38,.175,.1),1.)

    def test_verified_startup_is_bounded_and_does_not_authorize_steady_crawl(self):
        window=module.GaitStartupWindow()
        self.assertTrue(window.eligible(.05,.32,True,10.))
        self.assertTrue(window.eligible(.18,.32,True,10.6))
        self.assertFalse(window.eligible(.18,.32,True,10.7))
        self.assertFalse(window.eligible(.18,.32,True,11.))
        self.assertFalse(window.eligible(.22,.32,True,11.1))
        self.assertTrue(window.eligible(.05,.32,True,12.))
        self.assertFalse(window.eligible(.05,.32,False,12.1))
        self.assertFalse(window.eligible(.05,.18,True,12.2))
        self.assertFalse(window.eligible(float('nan'),.32,True,12.3))

    def test_pose_compensation_removes_static_wall_approach_with_lagged_velocity(self):
        guard=module.ClosingApproach()
        wall=[(1.8,y) for y in (-.12,-.08,-.04,0.,.04,.08,.12)]
        for i in range(6):
            px,py,yaw=.025*i+.002*i*i,.004*i,.012*i
            c,s=math.cos(yaw),math.sin(yaw)
            points=[(c*(x-px)+s*(y-py),-s*(x-px)+c*(y-py)) for x,y in wall]
            guard.observe(points,10.+i/15,(0.,0.,0.),(px,py,yaw))
            self.assertAlmostEqual(guard.closing,0.)
            self.assertEqual(guard.scale(.18,10.+i/15),1.)

    def test_pose_compensation_preserves_oncoming_wall_detection(self):
        guard=module.ClosingApproach()
        for i in range(3):
            px=.03*i
            points=[(1.8-.13*i,y) for y in (-.08,-.04,0.,.04,.08)]
            guard.observe(points,10.+i/15,(0.,0.,0.),(px,0.,0.))
        self.assertGreater(guard.closing,1.)
        self.assertLess(guard.scale(.45,10.15),.35)

    def test_stale_command_does_not_hide_a_blocked_body_in_diagnostics(self):
        self.assertEqual(module.motion_stop_reason(True,True,True,False,True,False,True),
                         'occupied_footprint')

    def test_passed_obstacle_releases_caution_without_bypassing_rear_corner_braking(self):
        self.assertEqual(module.close_clearance_scale([(-.20,.20)],.65,0.,0.,.38,.175),1.)
        self.assertLess(module.close_clearance_scale([(.20,.20)],.65,0.,0.,.38,.175),1.)
        self.assertLess(module.close_clearance_scale([(-.20,.20)],0.,0.,1.4,.38,.175),1.)
        self.assertFalse(turn_is_clear([(-.20,.20)],.24,0.,-.65,.38,.175,1.))

    def test_resampling_a_static_slanted_surface_does_not_invent_approach(self):
        guard = module.ClosingApproach()
        for i in range(6):
            # Slide sampling locations along a stationary diagonal wall while
            # the robot moves forward. Longitudinal nearest-point differences
            # were consistently nonzero in this case despite ego compensation.
            shift = -.03*i
            points = [(2.+1.2*y-.03*i, y) for y in
                      (-.4+j*.08+shift for j in range(13))]
            guard.observe(points, 10.+i/15, (.45, 0., 0.))
            self.assertAlmostEqual(guard.closing, 0.)
            self.assertEqual(guard.scale(.18, 10.+i/15), 1.)

    def test_a_supported_moving_face_brakes_early_despite_ego_motion(self):
        guard = module.ClosingApproach()
        for i in range(3):
            points = [(1.80-.13*i, y) for y in (-.08, -.04, 0., .04, .08)]
            guard.observe(points, 10.+i/15, (.45, 0., 0.))
        self.assertGreater(guard.closing, 1.)
        self.assertLess(guard.scale(.45, 10.15), .35)

    def test_a_corner_or_surface_extrapolation_is_not_a_supported_normal_track(self):
        f = module.ClosingApproach.surface_rate
        self.assertIsNone(f([(1.,0.,0.), (1.,.1,0.), (1.1,0.,0.)], .9, 0., .1))
        self.assertIsNone(f([(1.,-.1,0.), (1.,0.,0.), (1.,.1,0.)], .9, .3, .1))

    def test_one_return_stops_at_any_edge_of_the_existing_emergency_rectangle(self):
        for point in ((.51, .33), (-.51, -.33), (0., -.33)):
            self.assertFalse(module.stop_zone_clear([point]))
        self.assertTrue(module.stop_zone_clear([(.52, 0.), (0., .34)]))

    def test_new_close_obstacle_brakes_on_its_first_frame(self):
        guard = module.ClosingApproach()
        guard.observe([(.90, 0.)], 10.)
        self.assertLess(guard.scale(.45, 10.), .8)
        guard.observe([(.66, 0.)], 10.1)
        self.assertEqual(guard.scale(.45, 10.1), 0.)

    def test_oncoming_obstacle_limits_speed_before_ego_only_approach(self):
        static, moving = module.ClosingApproach(), module.ClosingApproach()
        ego = (.45,0.,0.)
        for guard in (static, moving): guard.observe([(1.80, .3)], 10., ego)
        static.observe([(1.77, .3)], 10.+1/15, ego)
        moving.observe([(1.67, .3)], 10.+1/15, ego)
        static.observe([(1.74, .3)], 10.+2/15, ego)
        moving.observe([(1.54, .3)], 10.+2/15, ego)
        self.assertEqual(static.scale(.45, 10.15), 1.)
        self.assertLess(moving.scale(.45, 10.15), .35)

    def test_sample_age_is_deducted_from_contact_time(self):
        guard = module.ClosingApproach()
        guard.observe([(1., 0.)], 10.)
        self.assertLess(guard.scale(.45, 10.2), guard.scale(.45, 10.))

    def test_clear_corridor_resets_closing_and_does_not_slow_an_away_turn(self):
        guard = module.ClosingApproach()
        guard.observe([(1.8, 0.)], 10.)
        guard.observe([(1.6, 0.)], 10.1)
        guard.observe([(1.4, 0.)], 10.2)
        self.assertLess(guard.scale(.45, 10.2), 1.)
        self.assertEqual(guard.scale(0., 10.2), 1.)
        guard.observe([(1.6, .60)], 10.3)
        self.assertEqual(guard.scale(.45, 10.3), 1.)

    def test_side_return_switch_cannot_project_motion_onto_a_static_frontal_wall(self):
        guard = module.ClosingApproach()
        guard.observe([(1.8,0.), (1.,.48)], 10.)
        guard.observe([(1.8,0.), (.7,.48)], 10.+1/15)
        self.assertEqual(guard.scale(.45,10.+1/15),1.)

    def test_static_ego_motion_is_not_reclassified_when_recovery_command_is_small(self):
        guard = module.ClosingApproach()
        for i in range(4):
            guard.observe([(1.8-.03*i,0.)],10.+i/15, (.45,0.,0.))
        self.assertEqual(guard.closing,0.)
        self.assertEqual(guard.scale(.02,10.2),1.)

    def test_recovery_does_not_repeatedly_multiply_a_soft_approach_limit(self):
        guard = module.ClosingApproach()
        for i in range(3):
            guard.observe([(1.94-i/15,0.)],10.+i/15)
        now = 10.+2/15+.10
        target = .45*guard.scale(.45,now)
        self.assertLess(target,.45)
        ramp = module.SafetyRecoveryRamp()
        ramp.apply((.10,0.,0.),now,False)
        previous = .10
        for i in range(1,4):
            time = now+i*.02
            recovered = ramp.apply((target,0.,0.),time,True)
            ratio = guard.braking_scale(*recovered,time,.51,.33)
            checked = tuple(ratio*v for v in recovered)
            ramp.commit_checked(checked)
            self.assertGreaterEqual(checked[0],previous)
            previous = checked[0]
        self.assertGreater(previous,.14)

    def test_recovery_hard_check_still_stops_imminent_moving_contact(self):
        guard = module.ClosingApproach()
        guard.observe([(.9,0.)],10.)
        guard.observe([(.66,0.)],10.1)
        self.assertEqual(guard.braking_scale(.18,0.,0.,10.12,.51,.33),0.)

    def test_safety_stop_and_reduction_are_never_delayed_by_the_recovery_ramp(self):
        ramp = module.SafetyRecoveryRamp()
        ramp.apply((.45, 0., .9), 10., False)
        self.assertEqual(ramp.apply((.1, 0., .2), 10.02, True), (.1, 0., .2))
        self.assertEqual(ramp.apply((0., 0., 0.), 10.04, True), (0., 0., 0.))

    def test_recovery_is_acceleration_bounded_without_amplifying_any_axis(self):
        ramp = module.SafetyRecoveryRamp()
        ramp.apply((0., 0., 0.), 10., True)
        old = (0., 0., 0.)
        for i in range(1, 50):
            new = ramp.apply((.45, 0., .30), 10.+i*.02, False)
            self.assertLessEqual(new[0]-old[0], .7*.02+1.e-9)
            self.assertLessEqual(new[2]-old[2], 1.2*.02+1.e-9)
            self.assertLessEqual(new[0], .45)
            self.assertLessEqual(new[2], .30)
            old = new
        self.assertEqual(old, (.45, 0., .30))

    def test_turn_caution_uses_whole_protected_sweep_and_keeps_near_obstacles_slow(self):
        far=module.close_clearance_scale([(.90,0.)],0.,0.,1.2,.45,.27)
        close=module.close_clearance_scale([(.60,0.)],0.,0.,1.2,.45,.27)
        inside=module.close_clearance_scale([(.45,.28)],0.,0.,1.2,.45,.27)
        self.assertEqual(far,1.)
        self.assertGreater(close,.70/1.2)
        self.assertLess(close,.80/1.2)
        self.assertAlmostEqual(inside,.70/1.2)

    def test_caution_preview_and_slew_match_feedback_and_reset_on_stale_or_stop(self):
        ahead=[(1.,.25),(1.,-.25)]
        self.assertEqual(module.close_clearance_scale(ahead,.8,0.,0.,.38,.175),1.)
        preview=module.anticipated_clearance_limits(ahead,.38,.175,.8,0.,0.)
        self.assertGreaterEqual(preview[0],.4);self.assertLess(preview[0],.55)
        self.assertEqual(module.anticipated_clearance_limits([(-.2,.25)],.38,.175,.8,0.,0.)[0],.9)
        envelope=module.SmoothCautionLimits()
        self.assertEqual(envelope.update((.8,1.4),1.,.8,1.4),(.8,1.4))
        value=envelope.update((.4,.7),1.05,.8,1.4)
        self.assertAlmostEqual(value[0],.77);self.assertAlmostEqual(value[1],1.34)
        for i in range(2,21):
            new=envelope.update((.4,.7),1.+i*.05,*value)
            self.assertGreaterEqual(new[0],value[0]-.0300001)
            self.assertGreaterEqual(new[0],.4);self.assertLessEqual(new[0],value[0]);value=new
        self.assertEqual(value[0],.4)
        self.assertAlmostEqual(envelope.update((.8,1.4),2.05,.4,.7)[0],.4225)
        self.assertEqual(envelope.update((.4,.7),3.,.8,1.4)[0],.4)
        self.assertEqual(envelope.update((.4,.7),3.05,0.,0.)[0],.4)
        self.assertEqual(envelope.update((.4,.7),3.1,.8,1.4,False)[0],.4)

    def test_extra_speed_requires_clearance_for_walking_and_pivots(self):
        for gap, speed in ((.10, .4), (.35, .8), (.45, .85), (.55, .9)):
            points = [(.20, .175 + gap)]
            self.assertAlmostEqual(.9 * module.close_clearance_scale(
                points, .9, 0., 0., .38, .175), speed)
            self.assertAlmostEqual(module.anticipated_clearance_limits(
                points, .38, .175, 0., 0., 0.)[0], speed)
        for gap, rate in ((.06, .7), (.20, 1.4), (.30, 1.475), (.40, 1.55)):
            points = [((.38**2 + .175**2)**.5 + gap, 0.)]
            for yaw in (-1.55, 1.55):
                self.assertAlmostEqual(abs(yaw) * module.close_clearance_scale(
                    points, 0., 0., yaw, .38, .175), rate)
                self.assertAlmostEqual(module.anticipated_clearance_limits(
                    points, .38, .175, 0., 0., yaw, True)[1], rate)

    def test_straight_pass_only_relaxes_soft_linear_limit_for_clear_sides(self):
        limits = module.anticipated_clearance_limits
        for sign in (-1., 1.):
            side = [(.20, sign*.575)]
            linear, yaw = limits(side, .30, .175, .5, 0., 0.)
            self.assertAlmostEqual(linear, .90)
            self.assertAlmostEqual(limits(side, .30, .175, .5, 0., 0.,
                                          allow_straight_pass=False)[0], .825)
            self.assertAlmostEqual(limits([(.20, sign*.475)], .30, .175, .5, 0., 0.)[0], .80)
            self.assertEqual(yaw, limits(side, .30, .175, 0., 0., 0.)[1])
            self.assertLessEqual(limits(side, .30, .175, .5, 0., sign*.4)[0], .825001)
            self.assertAlmostEqual(limits([(.20, sign*.375)], .30, .175, .5, 0., 0.)[0], .56)
            self.assertAlmostEqual(limits(side + [(.65, 0.)], .30, .175, .5, 0., 0.)[0], .40)

    def test_soft_caution_preserves_previous_close_limits_without_amplifying_slow_commands(self):
        for gap,speed in ((.05,.40),(.10,.40),(.15,.48),(.20,.56),(.25,.64),(.30,.72),(.35,.80)):
            points=[(.20,.175+gap)]
            self.assertAlmostEqual(.8*module.close_clearance_scale(points,.8,0.,0.,.38,.175),speed)
            for vx in (0.,.22,.40,.80):
                for wz in (-1.4,0.,1.4):
                    ratio=module.close_clearance_scale(points,vx,0.,wz,.38,.175)
                    self.assertGreaterEqual(ratio,.5)
                    self.assertLessEqual(ratio,1.)
            self.assertEqual(module.close_clearance_scale(points,.22,0.,0.,.38,.175),1.)
        # Soft caution never overrides the independent emergency stop.
        self.assertEqual(braking_speed_scale([(.20,0.)],.4,0.,0.,.38,.175,.05),0.)

    def test_moderate_passing_gap_can_walk_faster_than_the_narrow_corridor(self):
        narrow = .55*module.close_clearance_scale([(.2,.35)], .55, 0., 0., .45, .27)
        moderate = .55*module.close_clearance_scale([(.2,.47)], .55, 0., 0., .45, .27)
        self.assertAlmostEqual(narrow,.40)
        self.assertGreater(moderate,.40)

    def test_yaw_reversal_during_caution_does_not_restart_the_forward_gait(self):
        ramp = module.SafetyRecoveryRamp()
        ramp.apply((.18, 0., .1), 10., False)
        result = ramp.apply((.18, 0., -.1), 10.02, True)
        self.assertAlmostEqual(result[0], .18)
        self.assertAlmostEqual(result[2], -.024)
        ramp.commit_checked((0., 0., 0.))
        result = ramp.apply((.18, 0., -.1), 10.04, True)
        self.assertLessEqual(result[0], .014000001)

    def test_clearance_speed_changes_continuously_at_the_old_binary_boundary(self):
        a = module.close_clearance_scale([(.6, .49999)], .45, 0., 0.)
        b = module.close_clearance_scale([(.6, .50001)], .45, 0., 0.)
        self.assertLess(abs(a-b), .0001)
        speeds = [module.close_clearance_scale([(.48, y)], .45, 0., 0.)
                  for y in (.40, .45, .50, .55, .60)]
        self.assertEqual(speeds, sorted(speeds))

    def test_relaxing_a_partial_dynamic_limit_is_ramped_too(self):
        ramp = module.SafetyRecoveryRamp()
        ramp.apply((.1, 0., 0.), 10., False)
        ramp.apply((.1, 0., 0.), 10.02, True)
        self.assertLessEqual(ramp.apply((.3, 0., 0.), 10.04, True)[0], .114000001)

    def test_idle_zero_does_not_forget_a_previous_safety_stop(self):
        ramp = module.SafetyRecoveryRamp()
        ramp.apply((0., 0., 0.), 10., True)
        ramp.apply((0., 0., 0.), 10.02, False)
        self.assertLessEqual(ramp.apply((.45, 0., 0.), 10.04, False)[0], .014000001)

    def test_long_callback_gap_cannot_bypass_recovery_acceleration(self):
        ramp = module.SafetyRecoveryRamp()
        ramp.apply((0., 0., 0.), 10., True)
        self.assertLessEqual(ramp.apply((.45, 0., .9), 15., False)[0], .035000001)

    def test_new_direction_is_bounded_and_invalid_commands_stop(self):
        ramp = module.SafetyRecoveryRamp()
        ramp.apply((.3, 0., .3), 10., False)
        result = ramp.apply((.3, 0., -.3), 10.02, True)
        self.assertLessEqual(abs(result[2]), .024000001)
        self.assertEqual(ramp.apply((float('nan'), 0., 0.), 10.04, False), (0., 0., 0.))

    def test_side_obstacle_does_not_fake_a_frontal_contact_on_an_away_arc(self):
        guard = module.ClosingApproach()
        guard.observe([(.515, .335)], 10.)
        self.assertEqual(guard.scale(.25, 10.05, wz=-.65), 1.)
        self.assertEqual(guard.scale(.25, 10.05, wz=.65), 0.)

    def test_narrow_corridor_is_slow_but_not_a_static_emergency(self):
        points = [(x, side*.36) for x in (.60, .80, 1.0) for side in (-1, 1)]
        self.assertTrue(module.stop_zone_clear(points))
        guard = module.ClosingApproach();guard.observe(points, 10.)
        self.assertEqual(guard.scale(.3, 10.05), 1.)
        safe_speed=.8*module.close_clearance_scale(points,.8,0.,0.)
        self.assertGreaterEqual(safe_speed,.22,'Soft caution must not prevent a stable gait')
        self.assertAlmostEqual(safe_speed,.4)
        self.assertEqual(braking_speed_scale(points,safe_speed,0.,0.,.51,.33,.05), 1.)

    def test_35cm_body_passes_50cm_corridor_but_stops_for_crossing_person(self):
        walls = [(float(x), side*.25) for x in (.2, .4, .6, 1., 1.5, 2.)
                 for side in (-1, 1)]
        # Overlapping 30 cm soft costmap inflation does not enlarge this
        # independent 35 cm physical execution envelope.
        front, width = .38, .175
        self.assertTrue(module.stop_zone_clear(walls, front, front, width))
        speed = .45*module.close_clearance_scale(walls, .45, 0., 0., front, width)
        self.assertGreaterEqual(speed, .22)
        self.assertTrue(turn_is_clear(walls, speed, 0., 0., front, width, 1.7))
        guard = module.ClosingApproach(stop_front=front)
        guard.observe(walls, 10.)
        self.assertEqual(guard.scale(speed, 10.05, path_half_width=width), 1.)
        guard.observe(walls+[(.30, 0.)], 10.1)
        self.assertEqual(guard.scale(speed, 10.12, path_half_width=width), 0.)

    def test_braking_extent_grows_with_speed_and_retains_the_scan_age_margin(self):
        low = .51+.18*braking_horizon(.18,0.,0.,.08)
        high = .51+.55*braking_horizon(.55,0.,0.,.08)
        self.assertGreater(high, .66)
        self.assertGreater(high, low)

    def test_close_obstacle_in_the_protected_footprint_stops_every_arc(self):
        for vx,wz in ((.3,0.),(0.,.65),(0.,-.65),(.18,-.4)):
            self.assertEqual(braking_speed_scale([(.46,.1)],vx,0.,wz,.51,.33,.08),0.)

    def test_no_full_speed_turn_beyond_braking_distance_is_required(self):
        points=[(.4,.42)]
        self.assertFalse(turn_is_clear(points,0.,0.,.3,.51,.33,1.5))
        self.assertEqual(braking_speed_scale(points,0.,0.,.3,.51,.33,.03),1.)

    def test_turn_recovery_stops_immediately_and_ignores_short_clear_windows(self):
        hold = module.ClearanceRecoveryHold()
        self.assertTrue(hold.allows(moving=True, permitted=True, now=1.00))
        self.assertFalse(hold.allows(moving=True, permitted=False, now=1.01))
        self.assertFalse(hold.allows(moving=True, permitted=True, now=1.02))
        self.assertFalse(hold.allows(moving=True, permitted=True, now=1.10))
        self.assertFalse(hold.allows(moving=True, permitted=False, now=1.11))
        self.assertFalse(hold.allows(moving=True, permitted=True, now=1.12))
        self.assertTrue(hold.allows(moving=True, permitted=True, now=1.23))
        self.assertFalse(hold.allows(moving=True, permitted=False, now=1.24))
        self.assertTrue(hold.allows(moving=False, permitted=True, now=1.25))
        self.assertFalse(hold.allows(moving=True, permitted=True, now=1.50))

    def test_translation_recovery_requires_new_observed_scans(self):
        hold = module.ClearanceRecoveryHold(clear_seconds=.08)
        hold.block()
        for _ in range(10):
            self.assertFalse(hold.allows(True, True, 1.00))
        self.assertFalse(hold.allows(True, True, 1.10, observed=False))
        self.assertFalse(hold.allows(True, True, 1.20))
        self.assertTrue(hold.allows(True, True, 1.30))

    def test_moving_pivot_veto_survives_short_clearance_and_scan_gap(self):
        hold = module.ClearanceRecoveryHold()
        hold.block(minimum_clear=.18)
        for stamp in (1., 1.067, 1.134, 1.134, 1.35, 1.417):
            self.assertFalse(hold.allows(True, True, stamp))
        self.assertFalse(hold.allows(True, False, 1.48))
        for stamp in (1.55, 1.617, 1.684):
            self.assertFalse(hold.allows(True, True, stamp))
        self.assertTrue(hold.allows(True, True, 1.75))
        hold.block()
        self.assertFalse(hold.allows(True, True, 1.82))
        self.assertTrue(hold.allows(True, True, 1.93))


if __name__ == '__main__': unittest.main()
