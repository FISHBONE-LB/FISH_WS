"""Regression checks for persistent metric environment-map construction."""

import importlib.util
from pathlib import Path
import tempfile
import unittest

import numpy as np

source = Path(__file__).resolve().parents[1] / 'scripts' / 'environment_grid.py'
spec = importlib.util.spec_from_file_location('environment_grid', source)
grid = importlib.util.module_from_spec(spec)
spec.loader.exec_module(grid)


class EnvironmentGridTests(unittest.TestCase):
    def test_ten_cm_policy_requires_confirmed_floor_and_keeps_taller_geometry(self):
        x,y=np.meshgrid(np.arange(-.5,.51,.05),np.arange(-.5,.51,.05))
        floor=np.column_stack((x.ravel(),y.ravel(),np.zeros(x.size)))
        extra=np.array([[.01,.01,.09],[.02,.02,.10],[.03,.03,.12],[3.,0.,.08]])
        points=np.vstack((floor,extra));before=points.copy()
        mask=np.r_[np.ones(len(floor),bool),np.zeros(len(extra),bool)]
        result,height=grid.anchored_reference_ground(points,mask,.05,.10)
        self.assertAlmostEqual(result[-4,2],0.)
        np.testing.assert_allclose(result[-3:],extra[-3:])
        np.testing.assert_allclose(height[-3:-1],[.10,.12])
        self.assertTrue(np.isnan(height[-1]))
        np.testing.assert_array_equal(points,before)

    def test_subthreshold_echo_requires_measured_floor_in_the_same_scan(self):
        points = np.array([[x,y,0.] for x in [-.06,.06] for y in [-.06,.06]] +
                          [[0.,0.,.08],[.01,.01,.10],[.02,.02,.115],[1.,0.,.08]])
        floor = points[:,2] == 0.
        def discard():
            return grid.reference_floor_echoes(points, points[:,2], floor)
        np.testing.assert_array_equal(np.flatnonzero(discard()), [4])
        self.assertFalse(grid.reference_floor_echoes(points, None, None).any())
        points[:4,1] = 0.
        self.assertFalse(discard().any())

    def test_live_floor_offset_does_not_promote_a_near_echo_to_history(self):
        # The stationary scan had a -.326 m ground plane, while old
        # keyframes fitted a floor around -.358 m in this area.
        xy = [[.62+dx, y] for dx in (-.08,-.03,.03,.08) for y in (0.,.09)]
        points = np.array([[x,y,-.326] for x,y in xy] +
                          [[.621,-.008,-.248],[.621,-.008,-.226],[.62,.01,-.20]])
        heights = points[:,2]+.326
        discard = grid.reference_floor_echoes(points, heights, abs(heights) <= .05)
        self.assertGreater(points[-3,2] + .358, .10)
        np.testing.assert_array_equal(np.flatnonzero(discard), [8])

    def test_known_floor_endpoint_survives_an_earlier_unclassified_voxel(self):
        points=np.array([[np.nan,0.,0.],[.01,.01,-.31],[.02,.02,-.32],
                         [.02,.02,-.20]],dtype=np.float32)
        preferred=np.array([False,False,True,False])
        filtered,indices=grid.voxel_filter(points,.05,True,preferred)
        np.testing.assert_array_equal(indices,[2,3])
        np.testing.assert_array_equal(filtered,points[indices])
        # The floor label stays on its own original endpoint. It is never
        # transferred onto the raised return in a different vertical voxel.
        np.testing.assert_array_equal(preferred[indices],[True,False])

    def test_only_measured_ground_can_anchor_reference_floor_not_a_tabletop(self):
        x,y=np.meshgrid(np.arange(-.5,.51,.05),np.arange(-.5,.51,.05))
        floor=np.column_stack((x.ravel(),y.ravel(),np.full(x.size,-.35))).astype(np.float32)
        table=floor.copy();table[:,2]=.55
        # Dense, flat and lower than nearby taller surfaces does not make a
        # table acquisition-confirmed ground.
        remote=table+[3.,0.,0.]
        points=np.vstack((floor,table,remote,[[.02,.02,-.23],[.03,.03,-.47]]))
        mask=np.r_[np.ones(len(floor),bool),np.zeros(len(points)-len(floor),bool)]
        actual,height=grid.anchored_reference_ground(points,mask)
        np.testing.assert_array_equal(height[:len(floor)],0.)
        self.assertTrue(np.all(height[len(floor):2*len(floor)]>.8))
        self.assertTrue(np.isnan(height[2*len(floor):3*len(floor)]).all())
        self.assertAlmostEqual(float(height[-2]),.12,places=5)
        self.assertTrue(np.isnan(height[-1]))
        np.testing.assert_allclose(actual[-2:],points[-2:])

    def test_missing_ground_labels_keep_geometry_unknown_instead_of_guessing_green(self):
        points=np.array([[x,y,.7] for x in np.arange(-.5,.51,.1)
                         for y in np.arange(-.5,.51,.1)],dtype=np.float32)
        cache=grid.ReferenceTileCache(.05,.05,.08)
        actual,height=cache.update({1:points},{1:np.zeros(len(points),bool)})
        self.assertTrue(np.isnan(height).all())
        np.testing.assert_allclose(np.sort(actual,axis=0),np.sort(points,axis=0))
        # Toggling the input's annotation mode invalidates cached inference.
        _,legacy=cache.update({1:points})
        self.assertTrue(np.isfinite(legacy).any())

    def test_reference_self_filter_matches_body_boundary_and_retains_floor(self):
        points=np.array([[0.,0.,-.23],[.30,.10,-.23],[.36,0.,-.23],
                         [.25,.18,-.23],[-.41,0.,-.23],[0.,.25,-.23],
                         [0.,0.,-.35],[0.,0.,-.42]])
        heights=np.array([.12]*6+[0.,-.07])
        keep=grid.reference_self_keep(points,heights,.3321600512)
        np.testing.assert_array_equal(keep,[False,False,True,True,True,True,True,True])
        # Unknown body-contained endpoints cannot be accumulated as structure;
        # exterior returns remain present even without a fitted plane.
        np.testing.assert_array_equal(grid.reference_self_keep(points,None,.3321600512),
                                      [False,False,True,True,True,True,False,False])

    def test_self_filter_input_remains_unchanged_while_reference_turns_with_its_frame(self):
        raw=np.array([[.1,.1,-.23],[.4,.1,-.23],[0.,0.,-.35]])
        original=raw.copy()
        height=np.array([.12,.12,0.])
        keep=grid.reference_self_keep(raw,height,.3321600512)
        for yaw in (0.,np.pi/2.,np.pi,1.5*np.pi):
            c,s=np.cos(yaw),np.sin(yaw)
            world=raw[keep].copy();world[:,:2]=world[:,:2]@np.array([[c,s],[-s,c]])
            self.assertEqual(len(world),2)
            self.assertEqual(np.count_nonzero(np.isclose(world[:,2],-.23)),1)
        np.testing.assert_array_equal(raw,original)

    def test_broad_captured_floor_overlap_corrects_geometry_and_keeps_low_obstacles(self):
        x,y=np.meshgrid(np.arange(-.5,.51,.04),np.arange(-.5,.51,.04))
        lower=np.column_stack((x.ravel(),y.ravel(),.10*x.ravel()-.35)).astype(np.float32)
        upper=lower.copy();upper[:,2]+=.12
        leg=np.array([[.02,.02,-.23],[.02,.02,-.13]],dtype=np.float32)
        points=np.vstack((lower,upper,leg));original=points.copy()
        mask=np.r_[np.ones(len(lower)+len(upper),dtype=bool),[False,False]]
        fused=grid.fuse_observed_floor(points,mask)
        corrected=np.abs(fused[len(lower):-2,2]-lower[:,2])<.015
        self.assertGreater(corrected.sum(),len(lower)*.90)
        np.testing.assert_array_equal(fused[-2:],leg)
        np.testing.assert_array_equal(points,original)

    def test_single_level_step_drop_and_unobserved_hole_cannot_activate_floor_fusion(self):
        x,y=np.meshgrid(np.arange(-.6,.61,.04),np.arange(-.6,.61,.04))
        points=np.column_stack((x.ravel(),y.ravel(),np.where(x.ravel()<0.,-.35,-.23))).astype(np.float32)
        # Both platforms may have independently valid acquisition-time ground.
        mask=np.ones(len(points),dtype=bool)
        np.testing.assert_array_equal(grid.fuse_observed_floor(points,mask),points)
        # A narrow conflicting step edge is not broad overlap in two axes.
        edge=points[np.abs(points[:,0])<.025].copy();edge[:,2]-=.12
        combined=np.vstack((points,edge))
        np.testing.assert_array_equal(grid.fuse_observed_floor(combined,np.ones(len(combined),bool)),combined)

    def test_capture_time_ground_labels_survive_overlapping_vertical_bands(self):
        x,y=np.meshgrid(np.arange(-.4,.41,.08),np.arange(-.4,.41,.08))
        lower=np.column_stack((x.ravel(),y.ravel(),np.full(x.size,-.35))).astype(np.float32)
        upper=lower.copy();upper[:,2]+=.12
        leg=np.array([[.02,.02,-.11],[.03,.03,-.10]],dtype=np.float32)
        observations={1:lower,2:upper,3:leg}
        masks={1:np.ones(len(lower),dtype=bool),2:np.ones(len(upper),dtype=bool)}
        cache=grid.ReferenceTileCache(.05,.05,.08)
        points,height=cache.update(observations,masks)
        self.assertTrue(np.all(height[points[:,2]<-.15]==0.))
        self.assertTrue(np.all(height[points[:,2]>-.15]>.1))
        # A changed classification invalidates the same immutable geometry.
        masks[2]=np.zeros(len(upper),dtype=bool)
        points,height=cache.update(observations,masks)
        self.assertTrue(np.any(height[np.isclose(points[:,2],-.23)]>.08))

    def test_voxel_indices_preserve_original_metadata_after_invalid_points(self):
        points=np.array([[np.nan,0.,0.],[.02,.02,.03],[.03,.02,.03],[.2,0.,0.]])
        chosen,indices=grid.voxel_filter(points,.05,True)
        np.testing.assert_array_equal(indices,[1,3])
        np.testing.assert_allclose(chosen,points[indices])

    def test_packed_floor_groups_match_exact_xy_sort(self):
        random = np.random.default_rng(17)
        points = random.uniform(-30, 30, (10000, 3)).astype(np.float32)
        points = np.vstack((points, points[:100]))
        for spacing in (.20, .075):
            expected = np.unique(np.floor(points[:, :2]/spacing).astype(np.int64),
                                 axis=0, return_inverse=True, return_counts=True)
            actual = grid.xy_cell_groups(points, spacing)
            for a, b in zip(actual, expected):
                np.testing.assert_array_equal(a, b)

    def test_tile_updates_reuse_distant_geometry_and_invalidate_removed_observations(self):
        cache = grid.ReferenceTileCache(.05, .05, .08)
        near = np.array([[.02, .02, -.35], [.08, .08, -.35]], dtype=np.float32)
        far = near + [20., 0., 0.]
        cache.update({1: near, 2: far})
        distant = cache.tiles[(10, 0)]
        cache.update({1: near, 2: far, 3: near + [.2, .2, 0.]})
        self.assertIs(cache.tiles[(10, 0)], distant)
        cache.update({1: near, 2: far})
        self.assertEqual(cache.last_rebuilt_tiles, 1)
        points, _ = cache.update({1: near})
        self.assertTrue((points[:, 0] < 1.).all())
        self.assertNotIn((10, 0), cache.tiles)
        points, _ = cache.update({})
        self.assertEqual(points.shape, (0, 3))
        self.assertFalse(cache.raw_tiles)

    def test_tile_correction_and_clear_match_a_fresh_cache_without_ghosts(self):
        cache = grid.ReferenceTileCache(.05, .05, .08)
        floor = np.array([[x, y, -.35] for x in np.arange(1.7, 2.3, .05)
                          for y in np.arange(-.3, .3, .05)], dtype=np.float32)
        obstacle = np.array([[2.02, .02, .3], [2.02, .02, .6]], dtype=np.float32)
        cache.update({1: floor, 2: obstacle})
        # Measured clearance removes an obstacle; a graph correction shifts floor.
        corrected = {1: floor + [2., 0., 0.]}
        actual, heights = cache.update(corrected)
        fresh = grid.ReferenceTileCache(.05, .05, .08)
        expected, expected_heights = fresh.update(corrected)
        np.testing.assert_allclose(actual, expected)
        np.testing.assert_allclose(heights, expected_heights)
        self.assertTrue((actual[:, 0] > 3.).all())
        self.assertTrue((actual[:, 2] < 0.).all())

    def test_tile_halo_preserves_sloping_floor_and_step_across_boundaries(self):
        x, y = np.meshgrid(np.arange(1.4, 2.6, .025), np.arange(-.6, .6, .025))
        points = np.column_stack((x.ravel(), y.ravel(), .1*x.ravel()-.5)).astype(np.float32)
        points = np.vstack((points, [[1.98, .02, -.262], [2.02, .02, -.258],
                                     [2.02, .02, .10]])).astype(np.float32)
        cache = grid.ReferenceTileCache(.05, .05, .08)
        actual, heights = cache.update({1: points})
        # Compare the same globally voxelized observations independent of ordering.
        raw = grid.voxel_filter(points, .05)
        expected, expected_heights = grid.flatten_reference_ground(raw, .05, .08)
        order = lambda p: np.lexsort((p[:, 2], p[:, 1], p[:, 0]))
        np.testing.assert_allclose(actual[order(actual)], expected[order(expected)], atol=1.e-6)
        np.testing.assert_allclose(heights[order(actual)], expected_heights[order(expected)], atol=1.e-6)

    def test_noisy_floor_stays_traversable_while_true_steep_slope_is_blocked(self):
        def points(degrees=0.,noise=False):
            values=[]
            for y in range(11):
                for x in range(11):
                    z=.08*x*np.tan(np.radians(degrees))
                    if noise and x==5 and y==5:z+=.05
                    values.extend([[x*.08+.01,y*.08+.01,z],[x*.08+.02,y*.08+.02,z]])
            return np.array(values)
        flat=grid.build_layers(points(noise=True),resolution=.08)
        self.assertLess(flat['surface_costs'].max(),90)
        steep=grid.build_layers(points(35.),resolution=.08)
        self.assertGreater(np.count_nonzero(steep['surface_costs']==100),60)

    def test_confirmed_clear_volume_preserves_floor_neighbour_and_unobserved_height(self):
        points=np.array([[1.,0.,-.37],[1.,0.,-.20],[1.,0.,.30],
                         [1.,.10,-.20],[3.,0.,-.20]])
        removed=grid.cleared_point_mask(points,[[1.,0.,-.25,.10,.04]])
        np.testing.assert_array_equal(removed,[False,True,False,False,False])
        self.assertFalse(grid.cleared_point_mask(points,[]).any())

    def test_stable_bounds_do_not_keep_old_obstacle_cells(self):
        points = np.array([[0.02, 0.02, 0], [0.04, 0.04, 0],
                           [2.02, 0.02, 0], [2.04, 0.04, 0]])
        before = grid.build_layers(points)
        bounds = np.r_[before['origin'], before['origin'] +
                       before['resolution'] * np.array([before['width'], before['height']])]
        after = grid.build_layers(points[:2], previous_bounds=bounds)
        self.assertEqual((before['width'], before['height']),
                         (after['width'], after['height']))
        np.testing.assert_allclose(before['origin'], after['origin'])
        self.assertEqual(np.count_nonzero(after['costs'] >= 0), 1)

    def test_flat_floor_has_metric_height_and_zero_cost(self):
        floor = np.array([[x + dx, y + dy, -0.78]
                          for x in [0, 0.2, 0.4] for y in [0, 0.2, 0.4]
                          for dx, dy in [(0.02, 0.02), (0.04, 0.04)]])
        layers = grid.build_layers(floor, resolution=0.2)
        self.assertEqual(len(layers['surface']), 9)
        np.testing.assert_allclose(layers['surface'][:, 2], -0.78)
        np.testing.assert_array_equal(layers['surface_costs'], 0)
        self.assertTrue(np.isnan(layers['elevation']).any())
        self.assertTrue((layers['costs'] == -1).any())

    def test_small_height_offsets_follow_local_floor_and_real_steps_remain(self):
        slope = .10
        x, y = np.meshgrid(np.arange(-.8, .81, .05), np.arange(-.8, .81, .05))
        floor = np.column_stack((x.ravel(), y.ravel(), slope*x.ravel() - .35))
        offsets = np.array([-.035, .04, .05, .06, .20])
        samples = np.column_stack((np.zeros(len(offsets)), offsets, offsets - .35))
        sparse = [[3., 3., .30]]
        original = np.vstack((floor, samples, sparse)).astype(np.float32)
        points, height = grid.flatten_reference_ground(original, .05)

        np.testing.assert_allclose(points[-6:-4, 2], -.35, atol=1.e-6)
        np.testing.assert_array_equal(height[-6:-4], 0.)
        np.testing.assert_array_equal(points[-4:, 2], original[-4:, 2])
        np.testing.assert_allclose(height[-4:-1], offsets[2:], atol=1.e-6)
        self.assertTrue(np.isnan(height[-1]))

    def test_wall_vertical_extent_becomes_high_cost(self):
        wall = np.array([[0.02, 0.02, -0.78], [0.04, 0.04, -0.1]])
        layers = grid.build_layers(wall)
        self.assertEqual(layers['surface_costs'][0], 100)

    def test_six_millimetre_floor_cells_have_zero_display_cost(self):
        points = [[x * .1 + d, y * .1 + d, -.35 + ((x+y) % 2) * .006]
                  for x in range(8) for y in range(8) for d in (.025, .065)]
        layers = grid.build_layers(points, resolution=.10)
        np.testing.assert_array_equal(layers['surface_costs'], 0.)

    def test_historical_floor_overlap_clears_shallow_duplicates_but_keeps_steps(self):
        x, y = np.meshgrid(np.arange(-.8, .81, .025), np.arange(-.8, .81, .025))
        floor = np.column_stack((x.ravel(), y.ravel(), np.full(x.size, -.35)))
        floor = floor[np.any(np.abs(floor[:, :2] - [.30, .30]) >= .11, axis=1)]
        samples = [[.02, .02, -.28], [.30, .30, -.28], [.02, .02, -.23]]
        points, height = grid.flatten_reference_ground(np.vstack((floor, samples)), .05, .08)
        np.testing.assert_allclose(points[-3:, 2], [-.35, -.28, -.23], atol=1.e-6)
        np.testing.assert_allclose(height[-3:], [0., .07, .12], atol=1.e-6)

    def test_step_marks_both_sides(self):
        points = np.array([[0.02, 0.02, 0], [0.04, 0.04, 0],
                           [0.22, 0.02, 0.3], [0.24, 0.04, 0.3]])
        layers = grid.build_layers(points, resolution=0.2)
        np.testing.assert_array_equal(layers['surface_costs'], [100, 100])

    def test_history_stays_when_live_scan_moves_away(self):
        old = np.array([[0.02, 0.02, 0], [0.04, 0.04, 0]])
        new = old + np.array([2, 0, 0])
        layers = grid.build_layers(np.concatenate([old, new]))
        self.assertEqual(len(layers['surface']), 2)
        self.assertGreater(layers['surface'][:, 0].ptp(), 1.5)

    def test_pose_correction_rebuild_does_not_leave_old_ghost(self):
        scan = np.array([[0.02, 0.02, 0], [0.04, 0.04, 0]])
        before = grid.pose_matrix([2, 0, 0, 0, 0, 0, 1])
        after = grid.pose_matrix([1, 0, 0, 0, 0, 0, 1])
        old = grid.build_layers(grid.transform_points(scan, before))
        corrected = grid.build_layers(grid.transform_points(scan, after))
        self.assertLess(corrected['surface'][:, 0].max(), old['surface'][:, 0].min())
        self.assertEqual(len(corrected['surface']), 1)

    def test_quaternion_is_normalized(self):
        transform = grid.pose_matrix([0, 0, 0, 0, 0, 2, 2])
        result = grid.transform_points(np.array([[1, 0, 0]]), transform)
        np.testing.assert_allclose(result, [[0, 1, 0]], atol=1.e-6)
        with self.assertRaises(ValueError):
            grid.pose_matrix([0, 0, 0, 0, 0, 0, 0])

    def test_voxel_filter_and_invalid_points(self):
        points = np.array([[0.01, 0.02, 0.03], [0.02, 0.03, 0.04], [np.nan, 0, 0]])
        self.assertEqual(len(grid.voxel_filter(points, 0.1)), 1)
        self.assertIsNone(grid.build_layers(np.array([[np.inf, 0, 0]])))

    def test_packed_voxels_preserve_first_points_and_negative_coordinate_order(self):
        random = np.random.default_rng(42)
        for points, leaf in [(random.uniform(-8, 8, (10000, 3)), 0.15),
                             (np.array([[-1.e6, 0, 0], [1.e6, 1.e6, 1.e6],
                                        [-1.e6, 0, 0]]), 1.e-4)]:
            points = np.asarray(points, dtype=np.float32)
            keys = np.floor(points / leaf).astype(np.int64)
            _, indices = np.unique(keys, axis=0, return_index=True)
            expected = points[np.sort(indices)]
            np.testing.assert_array_equal(grid.voxel_filter(points, leaf), expected)

    def test_reference_transform_precision_at_map_extent(self):
        points = np.random.default_rng(5).uniform(-60, 60, (1000, 3)).astype(np.float32)
        matrix = grid.pose_matrix([30, -30, 1, 0.02, 0.1, 0.3, 0.94])
        expected = points @ matrix[:3, :3].T + matrix[:3, 3]
        result = grid.transform_points(points, matrix)
        self.assertEqual(result.dtype, np.float32)
        np.testing.assert_allclose(result, expected, atol=2.e-5)

    def test_extent_bounds_memory_and_npz_preserves_unknown(self):
        points = np.array([[-100, 0, 0], [-99.99, 0.01, 0],
                           [100, 0, 0], [100.01, 0.01, 0]])
        layers = grid.build_layers(points, max_extent=6.0)
        self.assertTrue(layers['clipped'])
        self.assertLessEqual(layers['width'], 41)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'elevation.npz'
            np.savez_compressed(path, elevation_m=layers['elevation'])
            with np.load(path) as saved:
                np.testing.assert_array_equal(saved['elevation_m'], layers['elevation'])


if __name__ == '__main__':
    unittest.main()
