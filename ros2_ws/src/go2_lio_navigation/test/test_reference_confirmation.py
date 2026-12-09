"""Static-reference admission must not turn near-body returns into trails."""
from pathlib import Path
from types import SimpleNamespace
import collections
import sys
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from environment_grid import ReferenceTileCache,confirmed_reference_selection,pose_matrix,transform_points
from environment_mapper import EnvironmentMapper,cloud_message
from builtin_interfaces.msg import Time


class ReferenceConfirmationTests(unittest.TestCase):
    def test_close_pending_floor_far_and_unknown_provenance_are_distinct(self):
        points=np.array([[.61,.1,-.2],[.2,.2,-.35],[1.4,.1,-.2],[.3,.1,-.2]])
        origins=np.zeros((4,2));origins[-1]=np.nan
        selected=confirmed_reference_selection(points,np.array([False,True,False,False]),
                                                origins,np.arange(4))
        np.testing.assert_array_equal(selected,[1,2,3])

    def test_translated_views_confirm_fixed_world_structure_not_body_locked_trails(self):
        # Fixed endpoints share a world voxel; body-locked returns move with
        # their observers and have no translated corroboration at either site.
        points=np.array([[.61,.1,-.2],[.62,.1,-.2],[.3,-.2,-.2],[.55,-.2,-.2]])
        origins=np.array([[0.,0.],[.25,0.],[0.,0.],[.25,0.]])
        selected=confirmed_reference_selection(points,np.zeros(4,bool),origins,np.arange(4))
        np.testing.assert_array_equal(selected,[0,1])
        selected=confirmed_reference_selection(points[:2],np.zeros(2,bool),
                                                np.zeros((2,2)),np.arange(2))
        self.assertEqual(len(selected),0)  # Repetition alone is not translation.

    def test_corrected_origin_replacement_and_removal_invalidate_evidence(self):
        cache=ReferenceTileCache(.05,.05,.08)
        p=np.array([[.61,.1,-.2]],dtype=np.float32)
        q=np.array([[.62,.1,-.2]],dtype=np.float32)
        observations={1:p,2:q};masks={1:np.zeros(1,bool),2:np.zeros(1,bool)}
        origins={1:np.zeros((1,2)),2:np.array([[.25,0.]])}
        self.assertEqual(len(cache.update(observations,masks,origins)[0]),1)
        origins[2]=np.array([[.05,0.]])
        self.assertEqual(len(cache.update(observations,masks,origins)[0]),0)
        origins[2]=np.array([[.25,0.]])
        self.assertEqual(len(cache.update(observations,masks,origins)[0]),1)
        observations.pop(2)
        self.assertEqual(len(cache.update(observations,masks,origins)[0]),0)
        # Disabling admission restores the generic unfiltered reference.
        actual,height=cache.update(observations,masks)
        np.testing.assert_array_equal(actual,p)
        self.assertTrue(np.isnan(height).all())

    def test_a_previous_distant_view_is_not_erased_when_robot_moves_near_it(self):
        cache=ReferenceTileCache(.05,.05,.08)
        p=np.array([[1.4,.1,-.2]],dtype=np.float32)
        origins={1:np.zeros((1,2)),2:np.array([[1.2,0.]])}
        actual,_=cache.update({1:p,2:p},{},origins)
        np.testing.assert_array_equal(actual,p)

    def test_refresh_attaches_actual_acquisition_body_origin_to_selected_endpoint(self):
        # The active anchor remains unchanged while a body moves and turns.
        # The offset sensor traces an arc around the actual body centre.
        offset=.2821600512
        raw=np.array([[.51,.11,-.2],[.515,.11,-.2],[1.1,.2,-.35]],dtype=np.float32)
        stamp=Time(sec=10)
        cloud=cloud_message(raw,stamp,'sensor')
        sensor_pose=(.25,offset,0.,0.,0.,np.sin(np.pi/4),np.cos(np.pi/4))
        node=SimpleNamespace(poses={1:(0.,0.,0.,0.,0.,0.,1.)},
            body_cache=collections.deque([(10_000_000_000,cloud)]),last_refresh=-1.e30,
            refresh_period=.5,refresh_window=.6,max_range=6.,min_z=-1.4,max_z=1.5,leaf=.05,
            raw_poses={10_000_000_000:sensor_pose},anchor_raw_poses={1:np.eye(4)},
            scans={},scan_ground={},scan_origins={},pending_floor={},scan_observed={},
            world_cache={},world_origin_cache={},pose_revision=0,
            get_clock=lambda:SimpleNamespace(now=lambda:SimpleNamespace(nanoseconds=10_050_000_000)),
            reference_input=lambda p,*_: (p,np.array([False,False,True])),
            viewing_origin=lambda _:np.array([-offset,0.,0.]))
        EnvironmentMapper.refresh_keyframe(node)
        expected=transform_points(raw,pose_matrix(sensor_pose))
        # Voxel selection keeps paired provenance and floor metadata.
        np.testing.assert_allclose(node.scans[1],expected[[0,2]],atol=1.e-7)
        np.testing.assert_allclose(node.scan_origins[1],[[.25,0.,0.],[.25,0.,0.]],atol=1.e-7)
        np.testing.assert_array_equal(node.scan_ground[1],[False,True])


if __name__=='__main__':unittest.main()
