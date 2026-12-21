"""Delayed geometry evidence must progress without weakening occupied writes."""
from collections import deque
from concurrent.futures import Future
import math
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np
from sensor_msgs.msg import PointCloud2,PointField

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from obstacle_memory import RememberedObstacles
from obstacle_memory_model import ObstacleMemory


class ClearingLatencyTests(unittest.TestCase):
    def fixture(self):
        memory=ObstacleMemory(require_3d_clearing=True,max_observation_gap=.60)
        memory.mark_xyz([[1.,0.,.2]],(0.,0.,0.),8.)
        node=SimpleNamespace(
            memory=memory,localized=True,fault=None,clearing=None,
            cpu_budget=SimpleNamespace(sample=lambda:None, overloaded=False),
            clearing_result_max_age=1.5,clearing_reset_stamp=9.,
            last_observation_stamp=9.,clearing_observation_resets=0,
            last_clearing_stamp=9.,last_clearing_result_age=None,
            next_clearing=math.inf,next_far_clearing=0.,near_priority_jobs=0,near_pass_due=False,
            clearing_rate=6.,clearing_jobs=0,
            clearing_removed=0,stale_clearing_results=0,
            max_processing_ms=0.,ray_failures=0,occupancy_revision=0,
            motion=Mock(dynamic_cells={}),publish_points=Mock(),publish_maps=Mock(),
            publish_clear_volumes=Mock(),clearing_ground=None,
            processed=deque(),worker=Mock(),clouds={},ground_planes={},
            observation_transform=Mock())
        node.now=10.
        node.get_clock=lambda:SimpleNamespace(now=lambda:SimpleNamespace(
            nanoseconds=int(node.now*1.e9)))
        return node

    def test_reference_clear_is_retried_after_measured_ground_recovers(self):
        from unittest.mock import patch
        node=self.fixture()
        node.deferred_reference_clears=deque()
        node.frame='odom_lio'
        node.clear_pub=Mock()
        node.publish_clear_volumes=lambda cells,ground,stamp: RememberedObstacles.publish_clear_volumes(node,cells,ground,stamp)
        cells=[(.65,0.,9.,None,0,.10,.60)]
        node.publish_clear_volumes(cells,None,9.8)
        self.assertEqual(len(node.deferred_reference_clears),1)
        node.clear_pub.publish.assert_not_called()
        key=(10,0)
        node.full_poses={key:object()}
        node.ground_planes={key:SimpleNamespace(header=object())}
        node.now=10.1
        with patch('obstacle_memory.world_ground_plane',return_value=[0.,0.,1.,0.]):
            RememberedObstacles.flush_reference_clears(node)
        self.assertFalse(node.deferred_reference_clears)
        node.clear_pub.publish.assert_called_once()
        message=node.clear_pub.publish.call_args.args[0]
        self.assertAlmostEqual(message.header.stamp.sec+message.header.stamp.nanosec/1.e9,9.8)
        self.assertEqual(message.width,1)

    def finish(self,node,stamp,age,updates,snapshot):
        node.now=stamp+age
        node.clearing=Future();node.clearing.set_result((updates,350.))
        node.clearing_context=(snapshot,stamp);node.clearing_keys=list(snapshot)
        RememberedObstacles.update_clearing(node)

    def test_delayed_clear_refreshes_maps_but_cannot_delete_newer_hit(self):
        node=self.fixture()
        node.memory.mark_xyz([[2.,0.,.2]],(0.,0.,0.),8.1)
        snapshot=node.memory.cells.copy()
        node.memory.mark_xyz([[2.,0.,.2]],(0.,0.,0.),10.2)
        updates=(np.array([0,1]),np.array([[9.,8.],[9.,8.]]),np.array([True,True]))
        self.finish(node,10.,.9,updates,snapshot)
        self.assertEqual(node.memory.points(),[(2.,0.)])
        self.assertEqual(node.clearing_jobs,1)
        node.publish_points.assert_called_once()
        node.publish_maps.assert_called_once()
        self.assertEqual(len(node.publish_clear_volumes.call_args.args[0]),1)

    def test_expired_results_and_results_before_sensor_gap_do_not_clear(self):
        for age,gap in ((1.6,False),(.9,True)):
            with self.subTest(age=age,gap=gap):
                node=self.fixture();snapshot=node.memory.cells.copy()
                if gap:RememberedObstacles.record_observation_continuity(node,10.5)
                self.finish(node,10.,age,(np.array([0]),np.array([[9.,8.]]),
                            np.array([True])),snapshot)
                self.assertEqual(node.memory.cells,snapshot)
                self.assertEqual(node.stale_clearing_results,1)
                node.publish_maps.assert_not_called()

    def test_short_localization_loss_discards_old_clear_and_waits_for_new_scan(self):
        node = self.fixture()
        node.pose, node.stamp = (0.,0.,0.), PointCloud2().header.stamp
        node.pending = deque([object()])
        node.processed.append((object(), node.pose))
        node.full_poses, node.pose_order = {(9, 0): object()}, deque([(9, 0)])
        node.deferred_reference_clears = deque([object()])
        node.walls, node.publish_display_cells = Mock(), Mock()
        node.body_frame, node.received_scans, node.process = 'body', 0, Mock()
        key, cell = next(iter(node.memory.cells.items()))
        node.memory.cells[key] = (*cell[:3], 9., 7, *cell[5:])
        snapshot = node.memory.cells.copy()
        job = node.clearing = Future()
        job.set_running_or_notify_cancel()
        node.clearing_context, node.clearing_keys = (snapshot, 9.95), [key]
        RememberedObstacles.on_localization_valid(node, SimpleNamespace(data=False))
        stale = PointCloud2()
        stale.header.frame_id, stale.header.stamp.sec = 'body', 10
        RememberedObstacles.on_scan(node, stale)
        node.now = 10.1
        RememberedObstacles.on_localization_valid(node, SimpleNamespace(data=True))
        job.set_result(((np.array([0]), np.array([[9.,8.]]), np.array([True])), 120.))
        RememberedObstacles.update_clearing(node)
        self.assertEqual(node.memory.cells, {key: cell})
        node.publish_clear_volumes.assert_not_called()
        self.assertIsNone(node.pose)
        self.assertIsNone(node.stamp)
        RememberedObstacles.on_scan(node, stale)
        node.frame, node.received_poses = 'odom_lio', 0
        stale_pose = SimpleNamespace(child_frame_id='body',
            header=SimpleNamespace(frame_id=node.frame, stamp=stale.header.stamp))
        RememberedObstacles.on_full_pose(node, stale_pose)
        self.assertFalse(node.pending or node.processed or node.full_poses or node.pose_order)
        self.assertFalse(node.deferred_reference_clears)
        fresh = PointCloud2()
        fresh.header.frame_id, fresh.header.stamp.sec = 'body', 10
        fresh.header.stamp.nanosec = 110000000
        node.now = 10.2
        RememberedObstacles.on_localization_valid(node, SimpleNamespace(data=True))
        RememberedObstacles.on_scan(node, fresh)
        self.assertEqual(list(node.pending), [fresh])

    def test_dispatch_gap_with_continuous_scans_keeps_confirmation_progress(self):
        for sensor_gap in (False,True):
            with self.subTest(sensor_gap=sensor_gap):
                node=self.fixture();node.last_clearing_stamp=10.
                key=next(iter(node.memory.cells));cell=node.memory.cells[key]
                node.memory.cells[key]=(*cell[:3],9.5,7,*cell[5:])
                node.last_observation_stamp=10.
                if not sensor_gap:
                    for stamp in (10.1,10.2,10.3,10.4,10.5,10.6):
                        RememberedObstacles.record_observation_continuity(node,stamp)
                RememberedObstacles.record_observation_continuity(node,10.7)
                scan=PointCloud2();scan.header.stamp.sec=10
                scan.header.stamp.nanosec=700000000
                scan.height=scan.width=1;scan.point_step=scan.row_step=12
                scan.fields=[PointField(name=k,offset=i*4,datatype=PointField.FLOAT32,count=1)
                             for i,k in enumerate(('x','y','z'))]
                scan.data=np.array([[3.,0.,0.]],dtype='<f4').tobytes()
                node.processed.append((scan,(0.,0.,0.)))
                node.clouds[(10,700000000)]=scan
                node.observation_transform.return_value=SimpleNamespace(transform=
                    SimpleNamespace(translation=SimpleNamespace(x=0.,y=0.,z=.2),
                                    rotation=SimpleNamespace(x=0.,y=0.,z=0.,w=1.)))
                node.now=10.8;node.next_clearing=0.
                RememberedObstacles.update_clearing(node)
                args=node.worker.submit.call_args.args
                changes,_=args[0](*args[1:])
                self.assertEqual(bool(changes[2][0]),not sensor_gap)
                self.assertEqual(int(changes[1][0,1]),1 if sensor_gap else 8)

    def test_validated_geometry_survives_dispatch_latency_but_expires_at_bound(self):
        for age,dispatched in ((.65,True),(.80,False)):
            with self.subTest(age=age):
                node=self.fixture();node.next_clearing=0.
                scan=PointCloud2();scan.header.stamp.sec=10
                node.processed.append((scan,(0.,0.,0.)))
                node.clouds[(10,0)]=scan
                node.observation_transform.return_value=SimpleNamespace(transform=
                    SimpleNamespace(translation=SimpleNamespace(x=0.,y=0.,z=.2)))
                node.now=10.+age
                RememberedObstacles.update_clearing(node)
                self.assertEqual(node.worker.submit.called,dispatched)

    def test_overdue_far_job_cannot_skip_its_reserved_near_pass(self):
        for near_present in (True, False):
            with self.subTest(near_present=near_present):
                node=self.fixture();node.next_clearing=0.;node.near_pass_due=True
                if not near_present:
                    node.memory.cells.clear()
                node.memory.mark_xyz([[3.,0.,.2]],(0.,0.,0.),9.)
                scan=PointCloud2();scan.header.stamp.sec=10
                node.processed.append((scan,(0.,0.,0.)))
                node.clouds[(10,0)]=scan
                node.observation_transform.return_value=SimpleNamespace(transform=
                    SimpleNamespace(translation=SimpleNamespace(x=0.,y=0.,z=.2)))
                node.now=10.1
                RememberedObstacles.update_clearing(node)
                self.assertEqual(list(node.clearing_context[0]),
                                 [(20,0)] if near_present else [(60,0)])
                self.assertEqual(node.near_priority_jobs, int(near_present))
                self.assertEqual(node.near_pass_due, not near_present)

    def test_unmeasured_ground_still_allows_paired_real_3d_rays(self):
        node=self.fixture();node.next_clearing=0.
        key=next(iter(node.memory.cells));cell=node.memory.cells[key]
        node.memory.cells[key]=(*cell[:3],9.,7,*cell[5:])
        scan=PointCloud2();scan.header.stamp.sec=10
        scan.fields=[PointField(name='unclassified',offset=12,
                                datatype=PointField.UINT8,count=1)]
        cloud=PointCloud2();cloud.header.stamp.sec=10
        cloud.height=cloud.width=1;cloud.point_step=cloud.row_step=12
        cloud.fields=[PointField(name=k,offset=i*4,datatype=PointField.FLOAT32,count=1)
                      for i,k in enumerate(('x','y','z'))]
        cloud.data=np.array([[3.,0.,0.]],dtype='<f4').tobytes()
        node.processed.append((scan,(0.,0.,0.)));node.clouds[(10,0)]=cloud
        node.observation_transform.return_value=SimpleNamespace(transform=SimpleNamespace(
            translation=SimpleNamespace(x=0.,y=0.,z=.2),
            rotation=SimpleNamespace(x=0.,y=0.,z=0.,w=1.)))
        node.now=10.1
        RememberedObstacles.update_clearing(node)
        self.assertTrue(node.worker.submit.called)
        args=node.worker.submit.call_args.args
        self.assertIsNone(args[8],'No floor/column inference without measured ground')
        changes,_=args[0](*args[1:])
        self.assertTrue(changes[2][0],'Eight real rays through the volume should clear it')

    def test_unmeasured_ground_without_paired_raw_cloud_cannot_clear(self):
        node=self.fixture();node.next_clearing=0.
        scan=PointCloud2();scan.header.stamp.sec=10
        scan.fields=[PointField(name='positive_only',datatype=PointField.UINT8,count=1)]
        node.processed.append((scan,(0.,0.,0.)));node.now=10.1
        RememberedObstacles.update_clearing(node)
        node.worker.submit.assert_not_called()


if __name__=='__main__':unittest.main()
