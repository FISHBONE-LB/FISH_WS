"""Late exact-stamp ground labels must enrich frozen reference endpoints."""
from pathlib import Path
import sys,unittest
from types import SimpleNamespace
import numpy as np
from geometry_msgs.msg import PoseStamped
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from environment_mapper import EnvironmentMapper

class PendingGroundTests(unittest.TestCase):
    def fixture(self):
        stamp=10_000_000_000
        raw=np.array([[.2,0.,-.35],[.3,0.,-.20],[.4,0.,-.35]],dtype=np.float32)
        node=SimpleNamespace(pending_floor={3:[(stamp,'sensor',raw,np.array([2,0,3]))]},
            scan_ground={3:np.zeros(4,dtype=bool)},pose_revision=0,ground_planes={},
            ground_extrinsics={('body','sensor'):np.eye(4)},flat_ground_tolerance=.05,
            get_clock=lambda:SimpleNamespace(now=lambda:SimpleNamespace(nanoseconds=10_500_000_000)))
        node.measured_floor=lambda p,s,f:EnvironmentMapper.measured_floor(node,p,s,f)
        return node,stamp

    def test_late_native_plane_filters_only_supported_echo_and_remaps_pending_indices(self):
        node,stamp = self.fixture()
        frame = 'unitree_lidar_aligned'
        raw = np.array([[x,y,-.35] for x in [-.06,.06] for y in [-.06,.06]] +
                       [[0.,0.,-.27],[.02,.02,-.24]])
        node.reference_structure_confirmation = True
        node.overlapping_floor_tolerance = .10
        node.ground_extrinsics[('body',frame)] = np.eye(4)
        plane = PoseStamped()
        plane.header.frame_id = 'body'
        plane.pose.position.z = -.35
        plane.pose.orientation.w = 1.
        node.ground_planes[stamp] = plane
        node.pending_floor[3] = [(stamp,frame,raw,np.arange(6)),
                                 (stamp+1,frame,raw[:1],np.array([6]))]
        node.world_cache = {}
        node.world_origin_cache = {}
        node.scans = {3:np.vstack((raw,raw[:1]))}
        node.scan_origins = {3:np.zeros((7,3))}
        node.scan_ground[3] = np.zeros(7,dtype=bool)
        for name in ('measured_heights','reference_echo_mask','remove_reference_points'):
            setattr(node,name,getattr(EnvironmentMapper,name).__get__(node))
        EnvironmentMapper.complete_pending_floor(node)
        np.testing.assert_array_equal(node.scan_ground[3],[1,1,1,1,0,0])
        np.testing.assert_allclose(node.scans[3][4],raw[5])
        self.assertEqual(len(node.scan_origins[3]),6)
        self.assertEqual(node.pending_floor[3][0][3].tolist(),[5])

    def test_late_plane_updates_only_its_original_selected_indices(self):
        node,stamp=self.fixture();original=node.scan_ground[3]
        EnvironmentMapper.complete_pending_floor(node)
        self.assertTrue(node.pending_floor);self.assertEqual(node.pose_revision,0)
        plane=PoseStamped();plane.header.frame_id='body'
        plane.pose.position.z=-.35;plane.pose.orientation.w=1.
        node.ground_planes[stamp+1]=plane  # A nearby timestamp is not its plane.
        EnvironmentMapper.complete_pending_floor(node)
        self.assertTrue(node.pending_floor)
        node.ground_planes[stamp]=plane
        EnvironmentMapper.complete_pending_floor(node)
        np.testing.assert_array_equal(node.scan_ground[3],[False,False,True,True])
        self.assertIsNot(original,node.scan_ground[3])
        self.assertFalse(original.any());self.assertFalse(node.pending_floor)
        self.assertEqual(node.pose_revision,1)

    def test_unobserved_plane_expires_without_creating_ground_or_erasing_geometry(self):
        node,stamp=self.fixture()
        node.get_clock=lambda:SimpleNamespace(now=lambda:SimpleNamespace(nanoseconds=stamp+2_100_000_000))
        original=node.scan_ground[3]
        EnvironmentMapper.complete_pending_floor(node)
        self.assertFalse(node.pending_floor)
        self.assertIs(node.scan_ground[3],original)
        self.assertFalse(original.any());self.assertEqual(node.pose_revision,0)
