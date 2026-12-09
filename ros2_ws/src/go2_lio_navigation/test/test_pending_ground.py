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
