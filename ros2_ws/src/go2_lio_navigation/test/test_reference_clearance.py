import sys
from pathlib import Path
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from reference_clearance import ReferenceRayCleaner


class ReferenceClearanceTests(unittest.TestCase):
    def setUp(self):
        self.cleaner=ReferenceRayCleaner()
        self.points=np.array([[1.,0.,.20],[1.,0.,0.]])
        self.heights=np.array([.20,0.])
        self.ends=np.array([[1.8,-.006,.10],[1.8,.006,.10]])

    def step(self,t,ends=None):
        ends=self.ends if ends is None else ends
        origins=np.tile([0.,0.,.35],(len(ends),1))
        return self.cleaner.update(self.points,self.heights,ends,origins,
                                   [0.,0.,1.,0.],[0.,0.,0.],t)

    def test_measured_crossings_remove_old_structure_but_keep_floor(self):
        self.assertEqual(len(self.step(0.)),0)
        self.assertEqual(len(self.step(.25)),0)
        cleared=self.step(.50)
        self.assertEqual(len(cleared),1)
        self.assertGreater(cleared[0,2],0.)

    def test_trail_beyond_three_metres_has_independent_budget_and_hit_veto(self):
        self.cleaner=ReferenceRayCleaner(max_points=1,extra_points=1)
        self.points=np.array([[.5,.5,.2],[.6,.5,.2],[4.,0.,.2],[4.,.01,0.]])
        self.heights=self.points[:,2]
        ends=np.array([[5.,-.008,.1625],[5.,.008,.1625]])
        self.step(0.,ends)
        self.step(.25,ends)
        self.assertEqual(len(self.step(.5,np.vstack((ends,[4.,0.,.2])))),0)
        self.assertEqual(len(self.step(.75,ends)),0)
        self.assertEqual(len(self.step(1.,ends)),0)
        cleared=self.step(1.25,ends)
        np.testing.assert_allclose(cleared[:,0],[4.])

    def test_sparse_low_history_needs_three_positive_frames_and_no_veto(self):
        self.points[0,2] = self.heights[0] = .115
        self.ends[:,2] = -.073
        miss = np.array([[1.8,.4,-.073]])
        for interlude in (miss, np.empty((0,3)), np.array([[1.,0.,.115]]),
                          np.array([[.85,0.,.151]])):
            self.cleaner = ReferenceRayCleaner()
            for t, ends in ((0.,None),(.25,miss),(.5,None),(.75,interlude)):
                self.assertEqual(len(self.step(t,ends)),0)
            self.assertEqual(len(self.step(1.)), int(interlude is miss))

    def test_sparse_history_cannot_use_expired_or_shifted_votes(self):
        self.points[0,2] = self.heights[0] = .115
        self.ends[:,2] = -.073
        miss = np.array([[1.8,.4,-.073]])
        self.step(0.)
        self.step(.25)
        for t in np.arange(.5,4.51,.25):
            self.assertEqual(len(self.step(t,miss)),0)
        self.assertEqual(len(self.step(4.75)),0)
        self.step(5.)
        self.points[0,0] += .01
        self.assertEqual(len(self.step(5.25)),0)

    def test_current_hit_or_unknown_resets_confirmation(self):
        for ends in (np.vstack((self.ends,[1.,0.,.2])),np.empty((0,3))):
            self.cleaner=ReferenceRayCleaner()
            self.step(0.);self.step(.25)
            self.assertEqual(len(self.step(.5,ends)),0)
            self.assertEqual(len(self.step(.75)),0)
            self.assertEqual(len(self.step(1.)),0)
            self.assertEqual(len(self.step(1.25)),1)

    def test_occluder_below_or_beside_volume_cannot_clear(self):
        for ends in (np.array([[.8,0.,.2],[.8,.006,.2]]),
                     np.array([[1.8,-.006,-1.],[1.8,.006,-1.]]),
                     np.array([[1.8,.2,.1],[1.8,.3,.1]])):
            self.cleaner=ReferenceRayCleaner()
            for t in (0.,.25,.5,.75):self.assertEqual(len(self.step(t,ends)),0)

    def test_gap_and_duplicate_frame_do_not_supply_votes(self):
        self.step(0.);self.step(.25)
        for _ in range(5):self.assertEqual(len(self.step(.25)),0)
        self.assertEqual(len(self.step(1.)),0)
        self.assertEqual(len(self.step(1.25)),0)
        self.assertEqual(len(self.step(1.5)),1)

    def test_many_points_in_voxel_do_not_replace_distinct_frames(self):
        self.points=np.tile(self.points[0],(20,1));self.heights=np.full(20,.2)
        self.assertEqual(len(self.step(0.)),0)
        self.assertEqual(len(self.step(.25)),0)
        self.assertEqual(len(self.step(.5)),1)

    def test_near_occupied_cells_cannot_starve_observed_trail_behind_budget(self):
        self.cleaner=ReferenceRayCleaner(max_points=1)
        self.points=np.array([[.5,0.,.2],[.8,0.,.2],[2.,0.,.2]])
        self.heights=np.full(3,.2)
        ends=np.array([[.5,0.,.2],[.8,0.,.2],[3.6,-.008,.1],[3.6,.008,.1]])
        removed=[]
        for t in np.arange(0.,4.5,.25):removed.extend(self.step(float(t),ends))
        self.assertTrue(any(abs(v[0]-2.)<.001 for v in removed))
        self.assertFalse(any(v[0]<1. for v in removed))

    def test_new_graph_vertex_does_not_discard_completed_clearing(self):
        from concurrent.futures import Future
        from types import SimpleNamespace
        from collections import deque
        from environment_mapper import EnvironmentMapper
        old=(0.,0.,0.,0.,0.,0.,1.)
        for moved in (False,True):
            future=Future();future.set_result(np.array([[1.,0.,.17,.23,.02]]))
            node=SimpleNamespace(clear_future=future,clear_graph={1:old},
                poses={1:((.1,)+old[1:] if moved else old),2:old},
                pending_clears=deque(),clear_header='header',latest_clear_rays=None,
                ray_cleaner=ReferenceRayCleaner())
            node.ray_cleaner.pending[(1,1,1)]=(0.,2)
            EnvironmentMapper.clear_reference_from_rays(node)
            self.assertEqual(len(node.pending_clears),0 if moved else 1)
            if moved:self.assertFalse(node.ray_cleaner.pending)
