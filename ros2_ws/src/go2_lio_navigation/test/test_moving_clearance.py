"""Wire-format and background-worker coverage for measured moving rays."""
import math
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from geometry_msgs.msg import TransformStamped
from sensor_msgs.msg import PointField

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from obstacle_memory import cloud_points, compute_clearing_delta, RememberedObstacles


def cloud(values,names,big=False):
    values=np.asarray(values,dtype='>f4' if big else '<f4').reshape(-1,len(names))
    return SimpleNamespace(height=1,width=len(values),point_step=4*len(names),
        is_bigendian=big,data=values.tobytes(),fields=[PointField(name=name,offset=i*4,
        datatype=7,count=1) for i,name in enumerate(names)],
        header=SimpleNamespace(frame_id='unitree_lidar_aligned',
                               stamp=SimpleNamespace(sec=10,nanosec=0)))


class MovingClearanceTests(unittest.TestCase):
    def test_full_pose_transforms_both_ends_and_origins(self):
        tf=TransformStamped();tf.transform.rotation.z=math.sqrt(.5)
        tf.transform.rotation.w=math.sqrt(.5)
        tf.transform.translation.x=1.;tf.transform.translation.y=2.
        names=('x','y','z','origin_x','origin_y','origin_z')
        for big in (False,True):
            msg=cloud([[2.,0.,.2,.1,.1,.2]],names,big)
            points,_=cloud_points(msg,tf)
            origins,_=cloud_points(msg,tf,names[3:])
            np.testing.assert_allclose(points,[[1.,4.,.2]],atol=1e-7)
            np.testing.assert_allclose(origins,[[.9,2.1,.2]],atol=1e-7)

    def test_worker_uses_acquisition_origin_and_requires_repeated_evidence(self):
        tf=TransformStamped();tf.transform.rotation.w=1.
        empty=cloud([],('x','y','z'))
        segments=cloud([[2.,.1,.2,0.,.1,.2]],
                       ('x','y','z','origin_x','origin_y','origin_z'))
        geometry=np.array([[.45,.1,10.,math.nan,0.,.15,.25],
                           [.45,.0225,10.,math.nan,0.,.15,.25]])
        for stamp in (10.1,10.2,10.31):
            (indices,state,remove),_=compute_clearing_delta(geometry,stamp,stamp-.1,
                (0.,0.,0.),empty,tf,4.,near_clearance_cloud=segments)
            self.assertEqual(indices.tolist(),[0])
            self.assertEqual(remove.tolist(),[stamp==10.31])
            geometry[indices,3:5]=state

    def test_new_topic_rejects_missing_origin_fields(self):
        node=SimpleNamespace(unitree_rays={})
        msg=cloud([[2.,0.,.2]],('x','y','z'))
        RememberedObstacles.on_unitree_rays(node,msg)
        self.assertFalse(node.unitree_rays)

