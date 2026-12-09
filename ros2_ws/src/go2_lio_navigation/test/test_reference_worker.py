"""Reference rebuilds must not block ingestion or queue stale snapshots."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from threading import Event
import collections,sys,time,unittest
import numpy as np
from nav_msgs.msg import Odometry
from geometry_msgs.msg import PoseStamped
from sensor_msgs.msg import PointCloud2
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from environment_mapper import EnvironmentMapper

class ReferenceWorkerTests(unittest.TestCase):
    def test_one_job_preserves_old_snapshot_while_ingestion_and_latest_revision_continue(self):
        entered=Event();release=Event();calls=[]
        old=np.array([[1.,0.,-.35]],dtype=np.float32);new=old+[.4,0.,0.]
        old_mask=np.array([False]);new_mask=np.array([True])
        def build(observations,masks):
            calls.append((observations[1],masks[1]));entered.set()
            if len(calls)==1:release.wait(2.)
            return observations[1].copy(),np.zeros(len(observations[1]),dtype=np.float32)
        executor=ThreadPoolExecutor(max_workers=1)
        node=SimpleNamespace(reference_future=None,reference_future_revision=-1,
            reference_executor=executor,history_points=np.empty((0,3)),history_heights=np.empty(0),
            history_revision=-1,pose_revision=1,world_cache={},scans={1:old},poses={1:(0.,)*7},
            scan_ground={1:old_mask},fallback=None,history_tiles=SimpleNamespace(update=build),
            valid=True,body_cache=collections.deque(maxlen=60),ground_planes=collections.OrderedDict(),
            raw_poses=collections.OrderedDict())
        node.world_scan=lambda key:node.scans[key]
        try:
            before=time.monotonic();points=EnvironmentMapper.historical_cloud(node)
            self.assertLess(time.monotonic()-before,.5)
            self.assertTrue(entered.wait(1.));self.assertEqual(len(points),0)
            # Ingestion still runs while the deliberately slow rebuild waits.
            cloud=PointCloud2();cloud.header.stamp.sec=1
            EnvironmentMapper.on_body(node,cloud)
            plane=PoseStamped();plane.header.stamp.sec=1
            EnvironmentMapper.on_ground(node,plane)
            odom=Odometry();odom.header.stamp.sec=1;odom.pose.pose.orientation.w=1.
            EnvironmentMapper.on_raw_pose(node,odom)
            self.assertEqual(len(node.body_cache),1)
            self.assertEqual(len(node.ground_planes),1)
            self.assertEqual(len(node.raw_poses),1)
            node.scans[1]=new;node.scan_ground[1]=new_mask;node.pose_revision=2
            for _ in range(4):EnvironmentMapper.historical_cloud(node)
            self.assertEqual(len(calls),1)
            release.set()
            deadline=time.monotonic()+2.
            while not node.reference_future.done() and time.monotonic()<deadline:time.sleep(.005)
            EnvironmentMapper.historical_cloud(node)
            deadline=time.monotonic()+2.
            while not node.reference_future.done() and time.monotonic()<deadline:time.sleep(.005)
            points=EnvironmentMapper.historical_cloud(node)
            np.testing.assert_array_equal(points,new)
            self.assertEqual(node.history_revision,2)
            self.assertEqual(len(calls),2)
            self.assertIs(calls[0][0],old);self.assertIs(calls[0][1],old_mask)
            self.assertIs(calls[1][0],new);self.assertIs(calls[1][1],new_mask)
        finally:
            release.set();executor.shutdown(wait=True,cancel_futures=True)
