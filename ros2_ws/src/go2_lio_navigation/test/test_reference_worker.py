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
    def test_ready_display_bypasses_busy_rebuild_without_scheduling_another_rebuild(self):
        from unittest.mock import Mock
        from rclpy.time import Time
        release=Event();entered=Event()
        reference=ThreadPoolExecutor(max_workers=1)
        display=ThreadPoolExecutor(max_workers=1)
        def busy():
            entered.set();release.wait(3.)
            return np.empty((0,3)),np.empty(0)
        future=reference.submit(busy)
        points=np.array([[0.,0.,0.],[.08,0.,0.]],dtype=np.float32)
        node=SimpleNamespace(valid=True,reference_future=future,reference_executor=reference,
            display_executor=display,display_future=None,display_future_revision=-1,
            reference_structure_confirmation=False,
            history_revision=5,history_points=points,history_heights=np.zeros(2),
            published_structure_revision=-1,last_structure_publish=-1.e30,cloud_rate=2.,
            poses={},tf=None,frame='map',structure_pub=Mock(),
            get_clock=lambda:SimpleNamespace(now=lambda:Time(seconds=10)))
        node.structure_pub.get_subscription_count.return_value=1
        try:
            self.assertTrue(entered.wait(1.))
            EnvironmentMapper.flush_reference_display(node)
            node.display_future.result(timeout=1.)
            EnvironmentMapper.flush_reference_display(node)
            self.assertEqual(node.published_structure_revision,5)
            node.structure_pub.publish.assert_called_once()
            self.assertIs(node.reference_future,future)
            self.assertFalse(future.done())
            self.assertIsNone(node.display_future)
        finally:
            release.set();reference.shutdown();display.shutdown()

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

    def test_display_work_is_bounded_and_does_not_block_input_callbacks(self):
        from unittest.mock import Mock,patch
        from rclpy.time import Time
        entered=Event();release=Event();executor=ThreadPoolExecutor(max_workers=1)
        points=np.array([[0.,0.,-.35]],dtype=np.float32)
        def display(p,h,c,limit,structure_confirmed):
            entered.set();release.wait(2.)
            return p,h,np.full(len(p),.08)
        node=SimpleNamespace(display_future=None,display_future_revision=-1,
            display_executor=executor,reference_structure_confirmation=True,history_revision=5,published_structure_revision=-1,
            history_heights=np.zeros(1),last_structure_publish=-1.e30,cloud_rate=1.,
            poses={},tf=None,frame='map',structure_pub=Mock(),
            get_clock=lambda:SimpleNamespace(now=lambda:Time(seconds=10)))
        node.structure_pub.get_subscription_count.return_value=1
        try:
            with patch('environment_mapper.reference_display_samples',side_effect=display) as build:
                before=time.monotonic();EnvironmentMapper.publish_structure_async(node,points,1.)
                self.assertLess(time.monotonic()-before,.2)
                self.assertTrue(entered.wait(1.))
                node.history_revision=7
                for _ in range(5):EnvironmentMapper.publish_structure_async(node,points,1.2)
                self.assertEqual(build.call_count,1)
                release.set();node.display_future.result(timeout=2.)
                EnvironmentMapper.publish_structure_async(node,points,2.)
                self.assertEqual(node.published_structure_revision,5)
                self.assertEqual(node.structure_pub.publish.call_count,1)
                self.assertEqual(node.structure_pub.publish.call_args.args[0].width,1)
        finally:
            release.set();executor.shutdown(wait=True,cancel_futures=True)

    def test_hidden_reference_raster_is_not_built_for_driving_view(self):
        from unittest.mock import Mock,patch
        from rclpy.time import Time
        pubs=[Mock() for _ in range(3)]
        for pub in pubs:pub.get_subscription_count.return_value=0
        node=SimpleNamespace(parent_launch_pid=0,valid=True,
            reconcile_keyframes=lambda:None,complete_pending_floor=lambda:None,
            refresh_keyframe=lambda:None,apply_clear_volumes=lambda:None,
            clear_reference_from_rays=lambda:None,
            fallback_pending=None,historical_cloud=lambda:np.empty((0,3)),
            publish_structure_async=Mock(),map_pub=pubs[0],surface_pub=pubs[1],
            environment_pub=pubs[2],get_clock=lambda:SimpleNamespace(now=lambda:Time(seconds=10)))
        with patch('environment_mapper.build_layers') as build:
            EnvironmentMapper.publish_map(node)
            build.assert_not_called()
            node.publish_structure_async.assert_called_once()

    def test_export_builds_metric_raster_when_only_driving_view_was_used(self):
        import tempfile
        from std_srvs.srv import Trigger
        with tempfile.TemporaryDirectory() as directory:
            points=np.array([[x,y,-.35] for x in np.arange(0.,.8,.025)
                             for y in np.arange(0.,.8,.025)],dtype=np.float32)
            node=SimpleNamespace(history_points=points,last_geometry=None,last_layers=None,
                resolution=.1,min_points=2,max_extent=10.,grid_bounds=None,
                output_directory=directory,frame='map',scans={1:points},poses={1:None})
            response=EnvironmentMapper.save(node,Trigger.Request(),Trigger.Response())
            self.assertTrue(response.success,response.message)
            self.assertIs(node.last_geometry,points)
            exported=Path(response.message)
            self.assertTrue((exported/'map.yaml').is_file())
            self.assertTrue((exported/'environment.pcd').is_file())
            elevation=np.load(exported/'elevation.npz')['elevation_m']
            self.assertTrue(np.isfinite(elevation).any())
