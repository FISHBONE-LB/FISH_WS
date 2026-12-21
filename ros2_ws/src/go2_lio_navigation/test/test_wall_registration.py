"""Regression for re-observing a fixed panel from a second L1 stop."""
import sys
import unittest
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from wall_registration import Match, WallRegistration, estimate_shift, register_walls


def panel(x, center=0., radius=.40):
    return np.array([(x, y, z) for y in np.arange(-radius, radius+.001, .04)+center
                     for z in np.arange(.10, .52, .04)])


def scene():
    rng = np.random.default_rng(451)
    # Independent landmarks in non-collinear directions. The wall doesn't vote.
    landmarks = np.vstack([rng.uniform([x-.15, y-.15, .10], [x+.15, y+.15, .55], (180, 3))
                           for x, y in [(-2., -.6), (-1., 2.), (1., 2.), (1., -2.)]])
    return landmarks, landmarks - [.20, 0., 0.]


class WallRegistrationTests(unittest.TestCase):
    def match(self, old, new):
        a, b = scene()
        geometry = np.array([[1.025, .025, 1., np.nan, 0., .12, .42],
                             [.825, .025, 5., np.nan, 0., .12, .42],
                             [.825, -.025, 5., np.nan, 0., .12, .42]])
        return register_walls([np.vstack([a, old])]*4, [np.vstack([b, new])]*4,
                              (0., 0., 0.), geometry, 4., .05, np.array([.28, 0., .32]))

    def test_consensus_merges_reobserved_wall_and_keeps_new_hits(self):
        old, new = panel(1.025), panel(.825)
        result = self.match(old, new)
        np.testing.assert_allclose(result.shift, [-.20, 0.], atol=.041)
        self.assertEqual(set(result.pairs), {(20, 0)})
        self.assertFalse(self.match(old, np.vstack((new, [1.02, .01, .25]))).pairs)

    def test_single_wall_no_drift_and_single_direction_are_insufficient(self):
        a, b = scene()
        pose = (0., 0., 0.)
        self.assertIsNone(estimate_shift(a, a, pose))
        self.assertIsNone(estimate_shift(a[:180], b[:180], pose))
        self.assertIsNone(estimate_shift(panel(-1., radius=3.), panel(-1.2, radius=3.), pose))

    def test_poles_opening_and_height_mismatch_remain(self):
        wall = panel(.825)
        self.assertFalse(self.match(panel(1.025, radius=.025), wall).pairs)
        self.assertFalse(self.match(panel(1.025), panel(.825, radius=.025)).pairs)
        self.assertFalse(self.match(panel(1.025), wall[np.abs(wall[:, 1])>.12]).pairs)
        self.assertFalse(self.match(panel(1.025), wall+[0., 0., .8]).pairs)

    def test_projection_reverts_on_motion_hit_expiry_or_lost_support(self):
        state = WallRegistration()
        state.stamp = 5.
        state.valid_until = 7.
        state.match = Match((-.2, 0.), {(20, 0): (1., ((16, 0), (16, -1)))})
        old = (1.025, .025, 1., None, 0, .12, .42)
        target = (.825, .025, 5., None, 0, .12, .42)
        memory = SimpleNamespace(cells={(20, 0):old, (16, 0):target, (16, -1):target})
        tracks = SimpleNamespace(tracks={}, dynamic_cells={})
        self.assertEqual(state.merged_keys(memory, tracks, now=state.stamp), {(20, 0)})
        self.assertEqual(state.merged_keys(memory, tracks, now=5.3), {(20, 0)})
        self.assertFalse(state.merged_keys(memory, tracks, now=5.41))
        self.assertFalse(state.merged_keys(memory, tracks, now=4.8))
        self.assertIs(memory.cells[20, 0], old)
        tracks.dynamic_cells[16, 0] = 1
        tracks.tracks[1] = dict(dynamic=True, stamp=5., trail=[
            (4.6, (.5, 0.), 0.), (4.7, (.6, 0.), 0.), (4.8, (.7, 0.), 0.), (5., (.8, 0.), 0.)])
        self.assertFalse(state.merged_keys(memory, tracks, now=state.stamp))
        tracks.tracks.clear()
        memory.cells[20, 0] = (*old[:2], 5., *old[3:])
        self.assertFalse(state.merged_keys(memory, tracks, now=state.stamp))
        memory.cells[20, 0] = old
        del memory.cells[16, 0]
        self.assertFalse(state.merged_keys(memory, tracks, now=state.stamp))
        memory.cells[16, 0] = target
        state.stamp = 6.5
        self.assertFalse(state.merged_keys(memory, tracks, now=state.stamp))

    def test_delayed_fit_cannot_cross_a_pose_change_or_reset(self):
        for reset in (True, False):
            state = WallRegistration()
            state._begin((0., 0., 0.))
            state.job_generation = state.generation
            state.job_stamp = 5.
            state.pending = Future()
            if reset:
                state.reset()
            else:
                state.observe(None, np.empty((0, 3)), (.4, 0., 0.), None, 5., None, None)
            state.pending.set_result(Match((-.2, 0.), {(1, 1): (1., ())}))
            state.observe(None, np.empty((0, 3)), (.4, 0., 0.), None, 5.1, None, None)
            self.assertFalse(state.match.pairs)

    def test_longer_landmark_window_still_requires_current_wall(self):
        a, b = scene()
        old = np.vstack((a, panel(1.025)))
        new = np.vstack((b, panel(.825)))
        geometry = np.array([[1.025, .025, 1., np.nan, 0., .12, .42],
                             [.825, .025, 5., np.nan, 0., .12, .42],
                             [.825, -.025, 5., np.nan, 0., .12, .42],
                             [.425, .375, 1., np.nan, 0., .15, .30]])
        def match(latest):
            return register_walls([old]*96, [new]*64 + latest, (0., 0., 0.),
                                  geometry, 4., .05, np.array([.28, 0., .32]))
        # Older landmarks in both halves of the extended window establish
        # alignment. They cannot replace a missing current wall.
        self.assertEqual(set(match([panel(.825)]*32).pairs), {(20, 0)})
        self.assertFalse(match([b]*32).pairs)
        self.assertFalse(match([new]*31 + [np.array([[1.025, .025, .27]])]).pairs)

    def test_stationary_registration_is_bounded_and_revalidates_before_renewal(self):
        from unittest.mock import Mock
        state = WallRegistration()
        worker = Mock()
        memory = SimpleNamespace(resolution=.05)
        def observe(t, x):
            state.observe(worker, np.empty((0, 3)), (x, 0., 0.), np.zeros(3), t,
                          memory, lambda: np.empty((0, 7)))
        for i in range(150):
            observe(i/15., 0.)
        self.assertEqual(len(state.frames), 96)
        for i in range(32):
            observe(10.+i/15., 1.)
        args = worker.submit.call_args.args
        self.assertEqual((len(args[1]), len(args[2])), (96, 32))
        worker.submit.reset_mock()
        state.pending = None
        state.reference = ((0., 0., 0.), -120., args[1])
        state.next_run = 0.
        observe(12.15, 1.)
        worker.submit.assert_not_called()
        state.next_run = 0.
        state.match = Match((-.2, 0.), {(20, 0): (1., ((16, 0), (16, -1)))})
        state.valid_until = 12.3
        observe(12.2, 1.)
        worker.submit.assert_called_once()
        state.pending = None
        state.next_run = 0.
        observe(12.4, 1.)
        worker.submit.assert_called_once()
