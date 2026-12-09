"""Reference display bounds, actual 3-D geometry, and supported noise merging."""
import unittest

import numpy as np
from sensor_msgs_py.point_cloud2 import create_cloud, read_points
from sensor_msgs.msg import PointField
from std_msgs.msg import Header
from geometry_msgs.msg import PoseStamped,Transform
from rclpy.time import Time

from go2_navigation.driving_cloud import (
    height_voxels, historical_voxels, reference_geometry, reference_voxel_indices,RollingLiveVoxels,
    STRUCTURE_SIZE,reference_display_samples,historical_layers,STRUCTURE_LOD_SIZES,
    reference_structure_keep,flat_reference_display,live_voxels)


class DrivingCloudTests(unittest.TestCase):
    def test_flat_history_and_two_metre_ceiling_do_not_modify_metric_source(self):
        points=np.array([[0.,0.,-.35],[1.,0.,-.23],[1.,1.,-.03],
                         [2.,1.,1.7],[2.,2.,1.8],[3.,1.,2.5]])
        heights=np.array([0.,0.,.20,2.,2.1,np.nan])
        before=points.copy();p,h,keep=flat_reference_display(points,heights)
        self.assertEqual(len(p),4)
        self.assertEqual(np.ptp(p[h==0.,2]),0.)
        np.testing.assert_allclose(p[:,2]-p[0,2],h)
        np.testing.assert_array_equal(points,before)
        np.testing.assert_array_equal(keep,[True,True,True,True,False,False])

    def test_live_ceiling_uses_measured_ground_not_world_origin(self):
        plane=PoseStamped();plane.pose.position.z=-.35;plane.pose.orientation.w=1.
        transform=Transform();transform.rotation.w=1.;transform.translation.z=4.
        fields=[PointField(name=n,offset=4*i,datatype=7,count=1) for i,n in enumerate(('x','y','z'))]
        scan=create_cloud(Header(frame_id='base_link'),fields,[[1.,0.,1.65],[2.,0.,1.66]])
        cloud=live_voxels(scan,plane,transform)
        self.assertEqual(cloud.width,1)
        self.assertGreater(float(read_points(cloud)['z'][0]),5.)

    def test_reference_speckles_require_floor_and_keep_connected_tall_and_unknown_geometry(self):
        ground=np.array([[x,y,-.35] for x in np.arange(-.2,2.3,.08)
                         for y in np.arange(-.2,.3,.08)])
        raised=np.array([[0.,0.,-.23],[.5,0.,-.23],[.58,0.,-.23],[.5,.08,-.23],
                         [1.,0.,-.1],[1.5,0.,-.23],[2.,0.,-.23],[3.,0.,-.23]])
        heights=np.array([.12,.12,.12,.12,.25,np.nan,.12,.12])
        original=raised.copy()
        keep=reference_structure_keep(ground,raised,heights)
        np.testing.assert_array_equal(keep,[False,True,True,True,True,True,False,True])
        np.testing.assert_array_equal(raised,original)
        # A narrow line of floor evidence cannot justify suppressing a point.
        line=np.array([[x,0.,-.35] for x in np.arange(-.2,.3,.08)])
        self.assertTrue(reference_structure_keep(line,raised[:1],heights[:1]).all())

    def test_distance_levels_keep_observed_near_floor_when_distant_map_grows(self):
        x,y=np.meshgrid(np.arange(-1.,1.,.08)+.01,np.arange(-1.,1.,.08)+.01)
        near=np.column_stack((x.ravel(),y.ravel(),np.full(x.size,-.35))).astype(np.float32)
        distant=near+[12.,0.,0.]
        # Many original distant observations used to consume the same uniform
        # sampling budget as the nearby observed floor.
        far=np.vstack([distant+[0.,0.,i*.05] for i in range(25)])
        source=np.vstack((near,far));height=np.r_[np.zeros(len(near)),far[:,2]+.35]
        points,h,sizes=reference_display_samples(source,height,(0.,0.))
        actual=points[np.isclose(sizes,.08)]
        self.assertEqual(len(actual),len(near))
        self.assertLessEqual(len(points),16000)
        np.testing.assert_allclose(np.unique(sizes),[.08,.32])
        # A real 12 cm object sharing a coarse floor voxel must survive.
        p,h,s=reference_display_samples(np.array([[9.,0.,-.32],[9.,0.,-.20]]),np.array([0.,.12]),(0.,0.))
        self.assertTrue(np.any(h>=.12))

    def test_lod_layers_have_disjoint_data_and_bounded_total_with_no_invented_points(self):
        rng=np.random.default_rng(6)
        source=rng.uniform([-12.,-12.,-.4],[12.,12.,2.],(60000,3)).astype(np.float32)
        p,h,s=reference_display_samples(source,source[:,2]+.4,(0.,0.),limit=1000)
        self.assertLessEqual(len(p),1000)
        fields=[PointField(name=n,offset=4*i,datatype=7,count=1)
                for i,n in enumerate(('x','y','z','height_above_ground','display_size'))]
        message=create_cloud(Header(frame_id='map'),fields,np.column_stack((p,h,s)))
        layers=historical_layers(message)
        self.assertEqual(len(layers),3)
        self.assertLessEqual(sum(c.width for c in layers),1000)
        floor=float(np.median(p[np.abs(h)<=.01,2]))
        expected=floor+h
        expected[np.abs(h)<=.01]=floor
        for cloud,size in zip(layers,STRUCTURE_LOD_SIZES):
            z=read_points(cloud)['z']+size/2
            selected=np.isclose(s,size)&(h<=2.+1.e-6)
            np.testing.assert_allclose(np.sort(z),np.sort(expected[selected]),atol=1.e-6)
    def test_capture_classified_floor_bands_share_one_measured_surface(self):
        fields=[PointField(name=n,offset=4*i,datatype=7,count=1)
                for i,n in enumerate(('x','y','z','height_above_ground'))]
        # The earlier band is higher: output selection must not depend on
        # the arrival order of two observations of the same ground column.
        points=np.array([[.01,.01,-.23,0.],[.01,.01,-.35,0.],
                         [.01,.01,-.13,.22]],dtype=np.float32)
        floor,raised,height=reference_geometry(create_cloud(Header(frame_id='map'),fields,points))
        np.testing.assert_allclose(floor,[[.01,.01,-.35]],atol=1.e-6)
        np.testing.assert_allclose(raised,[[.01,.01,-.13]],atol=1.e-6)
        np.testing.assert_allclose(height,[.22],atol=1.e-6)

    def test_neighbouring_floor_columns_remove_only_supported_duplicate_band(self):
        fields=[PointField(name=n,offset=4*i,datatype=7,count=1)
                for i,n in enumerate(('x','y','z','height_above_ground'))]
        points=np.array([[0.,0.,-.35,0.],[.12,0.,-.35,0.],[.06,.02,-.284,.066],
                         [.06,.02,-.23,.12],[.6,.02,-.284,.066],
                         [.7,-.2,-.30,np.nan]],dtype=np.float32)
        source=create_cloud(Header(frame_id='map'),fields,points);original=bytes(source.data)
        floor,raised,height=reference_geometry(source)
        self.assertTrue(np.allclose(floor[:,2],-.35))
        self.assertFalse(np.any(np.linalg.norm(raised-[.06,.02,-.284],axis=1)<1.e-5))
        self.assertTrue(np.any(np.linalg.norm(raised-[.06,.02,-.23],axis=1)<1.e-5))
        self.assertTrue(np.any(np.linalg.norm(raised-[.6,.02,-.284],axis=1)<1.e-5))
        output=read_points(historical_voxels(source))
        unknown=output['rgb'][np.abs(output['x']-.7)<.05]
        self.assertTrue(np.any(unknown==((97<<16)|(126<<8)|142)))
        self.assertEqual(bytes(source.data),original)

    def test_live_window_combines_quadrants_expires_trails_and_clears_on_source_loss(self):
        cache=RollingLiveVoxels()
        ground=PoseStamped();ground.pose.position.z=-.35;ground.pose.orientation.w=1.
        transform=Transform();transform.rotation.w=1.
        fields=[PointField(name=n,offset=4*i,datatype=7,count=1) for i,n in enumerate(('x','y','z'))]
        for i,point in enumerate(((1.,1.,0.),(-1.,1.,0.),(-1.,-1.,0.),(1.,-1.,0.))):
            stamp=Time(nanoseconds=10_000_000_000+i*60_000_000).to_msg()
            scan=create_cloud(Header(stamp=stamp,frame_id='base_link'),fields,[point])
            output=cache.update(scan,ground,transform)
        self.assertEqual(output.width,4)
        stamp=Time(nanoseconds=10_500_000_000).to_msg()
        scan=create_cloud(Header(stamp=stamp,frame_id='base_link'),fields,[(2.,0.,0.)])
        output=cache.update(scan,ground,transform)
        self.assertEqual(output.width,1)
        self.assertIsNone(cache.expire(Time(nanoseconds=10_800_000_000)))
        self.assertEqual(cache.expire(Time(nanoseconds=10_910_000_000)).width,0)
        self.assertIsNone(cache.expire(Time(nanoseconds=11_000_000_000)))
        cache.update(scan,ground,transform)
        self.assertEqual(cache.expire(Time(nanoseconds=10_510_000_000),force=True).width,0)

    def test_reference_boxes_merge_only_supported_low_bands_and_preserve_actual_heights(self):
        fields = [PointField(name=n, offset=4*i, datatype=7, count=1)
                  for i,n in enumerate(('x','y','z','height_above_ground'))]
        samples = np.array([[.01,.01,-.35,0.], [.02,.02,-.29,.06],
                            [.02,.02,-.20,.15], [1.02,.02,-.28,.07],
                            [2.02,.02,-.35,np.nan]], dtype=np.float32)
        source = create_cloud(Header(frame_id='map'), fields, samples)
        original = bytes(source.data)
        floor, raised, heights = reference_geometry(source)
        self.assertEqual(len(floor), 1)
        self.assertEqual(len(raised), 3)
        display = historical_voxels(source)
        self.assertEqual(display.width, 4)
        data = read_points(display)
        np.testing.assert_allclose(sorted(data['z']+STRUCTURE_SIZE/2), [-.35,-.35,-.28,-.20], atol=1.e-6)
        self.assertEqual(bytes(source.data), original)

    def test_bounded_source_preserves_the_exact_display_of_the_dense_reference(self):
        random = np.random.default_rng(13)
        points = random.uniform([-15, -15, -.4], [15, 15, 2.], (100000, 3)).astype(np.float32)
        heights = np.maximum(0., points[:, 2]+.35)
        header = Header(frame_id='map')
        expected = height_voxels(header, points, heights, .1, 16000)
        _, indices = reference_voxel_indices(points,.10)
        actual = height_voxels(header, points[indices], heights[indices], .1, 16000)
        self.assertLessEqual(len(indices), 16000)
        self.assertEqual(expected.data, actual.data)

    def test_limited_reference_covers_new_far_regions(self):
        points = np.column_stack((np.arange(20000)*.11, np.zeros(20000),
                                  np.full(20000, -.35))).astype(np.float32)
        cloud = height_voxels(Header(frame_id='map'), points,
                             np.zeros(len(points)), .10, 16000)
        data = read_points(cloud)
        self.assertEqual(cloud.width, 16000)
        self.assertGreater(data['x'].max(), points[-1, 0]-.2)
        self.assertLess(data['x'].min(), .2)
        np.testing.assert_allclose(data['z']+.05, -.35, atol=1.e-6)

    def test_integer_voxels_match_xyz_grouping_and_keep_first_height(self):
        rng = np.random.default_rng(3)
        points = rng.uniform(-3, 3, (10000, 3)).astype(np.float32)
        points = np.vstack((points, points[:100]))
        keys = np.floor(points / np.float32([.1, .1, .05])).astype(np.int64)
        cells, first = np.unique(keys, axis=0, return_index=True)
        cloud = height_voxels(Header(frame_id='map'), points,
                             np.zeros(len(points)), .10, 20000)
        data = read_points(cloud)
        np.testing.assert_allclose(data['x'], (cells[:, 0]+.5)*.1, atol=1.e-6)
        np.testing.assert_allclose(data['y'], (cells[:, 1]+.5)*.1, atol=1.e-6)
        np.testing.assert_allclose(data['z']+.05, points[first, 2], atol=1.e-6)

    def test_empty_display(self):
        cloud = height_voxels(Header(frame_id='map'), np.empty((0, 3)), np.empty(0), .1, 16)
        self.assertEqual(cloud.width, 0)
