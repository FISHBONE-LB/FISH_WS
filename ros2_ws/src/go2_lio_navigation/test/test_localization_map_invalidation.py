"""A stopped estimator must withdraw latched live maps, not erase memory."""
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock
import numpy as np
from nav_msgs.msg import OccupancyGrid
from sensor_msgs.msg import PointCloud2
from std_msgs.msg import Bool

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from obstacle_memory import RememberedObstacles
from wall_registration import Match, WallRegistration
from environment_terrain_display import EnvironmentTerrainDisplay


def fixture():
    source = OccupancyGrid()
    source.header.frame_id = 'odom_lio'
    source.info.width, source.info.height, source.info.resolution = 2, 2, .08
    source.info.origin.position.x = 1.2
    source.info.origin.orientation.w = 1.
    source.data = [100, 0, -1, 90]
    stamp = source.header.stamp
    node = SimpleNamespace(localized=False, pose=(0.,0.,0.), fault=None,
        maps={'local': source}, map_resolutions={'local': .04}, published_maps={},
        published_map_content={}, prepared_maps={}, occupancy_revision=0,
        navigation_publish_rate=15., resume_after_ns=-1,
        geometry_snapshot=lambda: np.empty((0, 7)), frame='odom_lio',
        map_publishers={'local': Mock()}, cpu_budget=SimpleNamespace(last_jobs={}, due=lambda *_a, **_kw: True),
        get_clock=lambda: SimpleNamespace(now=lambda: SimpleNamespace(to_msg=lambda: stamp, nanoseconds=0)),
        memory=SimpleNamespace(cells={(1,1): ('keep',)}))
    return node, source


def test_invalid_localization_replaces_occupied_and_free_with_unknown():
    node, source = fixture()
    RememberedObstacles.publish_maps(node, force=True)
    out = node.map_publishers['local'].publish.call_args.args[0]
    assert (out.info.width, out.info.height) == (4,4)
    assert np.all(np.asarray(out.data) == -1)
    assert out.info.origin.position.x == source.info.origin.position.x
    assert list(source.data) == [100,0,-1,90]
    assert node.memory.cells == {(1,1): ('keep',)}
    RememberedObstacles.publish_maps(node, force=True)
    assert node.map_publishers['local'].publish.call_count == 1


def test_fault_with_valid_flag_also_withdraws_old_map():
    node, _ = fixture(); node.localized = True; node.fault = 'worker failed'
    RememberedObstacles.publish_maps(node, force=True)
    assert set(node.map_publishers['local'].publish.call_args.args[0].data) == {-1}


def test_localization_loss_publishes_immediately():
    cell = (.175, .225, 1., None, 0, .15, .30)
    memory = SimpleNamespace(pending_hits={(1,2): (1., .15, .30)}, cells={(3,4): cell})
    node = SimpleNamespace(localized=True, publish_maps=Mock(), memory=memory,
        pending=[], processed=[], full_poses={}, pose_order=[], walls=Mock(), clearing=None,
        deferred_reference_clears=[], publish_points=Mock(), publish_display_cells=Mock())
    RememberedObstacles.on_localization_valid(node, Bool(data=False))
    assert node.localized is False
    assert memory.pending_hits == {}
    assert memory.cells == {(3,4): cell}
    node.publish_points.assert_called_once()
    node.publish_display_cells.assert_called_once()
    node.publish_maps.assert_called_once_with(force=True)


def test_recovery_waits_for_fresh_terrain_even_after_new_pose():
    node, source = fixture()
    RememberedObstacles.publish_maps(node, force=True)
    node.localized = True
    node.resume_after_ns = 1_000_000_000
    RememberedObstacles.publish_maps(node)
    publisher = node.map_publishers['local'].publish
    assert publisher.call_count == 1
    assert set(publisher.call_args.args[0].data) == {-1}
    source.header.stamp.sec = 2
    RememberedObstacles.publish_maps(node)
    assert publisher.call_count == 2
    assert 100 in publisher.call_args.args[0].data


def test_unchanged_occupancy_does_not_churn_inflation_and_clear_publishes_immediately():
    node, source = fixture()
    node.localized = True
    source.data = [0, 0, -1, 90]
    node.geometry_snapshot = lambda: np.array([[1.25, .02, 0., 0., 0., 0., .4]])
    RememberedObstacles.publish_maps(node)
    node.occupancy_revision += 1
    RememberedObstacles.publish_maps(node)
    publisher = node.map_publishers['local'].publish
    assert publisher.call_count == 1
    assert list(publisher.call_args.args[0].data).count(100) == 1
    node.geometry_snapshot = lambda: np.empty((0, 7))
    node.occupancy_revision += 1
    RememberedObstacles.publish_maps(node, force=True)
    assert publisher.call_count == 2
    assert 100 not in publisher.call_args.args[0].data


def test_historical_color_overlay_is_cleared_and_ignores_queued_old_clouds():
    stamp = OccupancyGrid().header.stamp
    node = SimpleNamespace(localized=True, output=Mock(),
        get_clock=lambda: SimpleNamespace(now=lambda: SimpleNamespace(to_msg=lambda: stamp)))
    EnvironmentTerrainDisplay.on_localization_valid(node, Bool(data=False))
    out = node.output.publish.call_args.args[0]
    assert out.width == 0 and len(out.data) == 0
    assert [f.name for f in out.fields] == ['x','y','z','intensity']
    EnvironmentTerrainDisplay.on_cloud(node, PointCloud2())
    assert node.output.publish.call_count == 1


def test_merged_wall_is_unknown_except_for_measured_occupancy_and_restores():
    node, source = fixture()
    node.localized = node.wall_enabled = True
    source.data = [0, 100, -1, 0]
    geometry = np.array([[1.21, .02, 0., 0., 0., 0., .4],
                         [1.25, .02, 0., 0., 0., 0., .4],
                         [1.30, .02, 0., 0., 0., 0., .4],
                         [1.25, .02, 1., 0., 0., 0., .4]])
    node.geometry_snapshot = lambda: geometry
    node.merged_wall_mask = lambda _: np.array([True, True, True, False])
    RememberedObstacles.publish_maps(node, force=True)
    out = node.map_publishers['local'].publish.call_args.args[0]
    assert list(out.data)[:4] == [-1, 100, 100, 100]
    node.merged_wall_mask = lambda _: None
    # No new terrain or obstacle scan arrives when a projection times out.
    RememberedObstacles.publish_maps(node)
    out = node.map_publishers['local'].publish.call_args.args[0]
    assert list(out.data)[:4] == [100, 100, 100, 100]
    assert list(source.data) == [0, 100, -1, 0]


def test_timer_restores_wall_when_scans_and_terrain_both_stop():
    node, source = fixture()
    node.localized = node.wall_enabled = True
    source.data = [0, 0, 0, 0]
    clock = SimpleNamespace(nanoseconds=5_100_000_000)
    node.get_clock = lambda: SimpleNamespace(now=lambda: clock)
    node.walls = WallRegistration()
    node.walls.stamp, node.walls.valid_until = 5., 7.
    node.walls.match = Match((-.2, 0.), {(24, 0): (1., ((20, 0), (20, -1)))})
    node.motion = SimpleNamespace(tracks={}, dynamic_cells={})
    node.memory.resolution = .05
    node.memory.cells = {
        (24, 0): (1.225, .025, 1., None, 0, .12, .42),
        (20, 0): (1.025, .025, 5., None, 0, .12, .42),
        (20, -1): (1.025, -.025, 5., None, 0, .12, .42)}
    geometry = np.array(list(node.memory.cells.values()), dtype=float)
    node.geometry_snapshot = lambda: geometry
    node.merged_wall_mask = lambda rows: RememberedObstacles.merged_wall_mask(node, rows)
    publisher = node.map_publishers['local'].publish
    RememberedObstacles.publish_maps(node)
    assert publisher.call_args.args[0].data[0] == -1
    clock.nanoseconds = 5_410_000_000
    RememberedObstacles.publish_maps(node)
    assert publisher.call_args.args[0].data[0] == 100
    RememberedObstacles.publish_maps(node)
    assert publisher.call_count == 2
    assert len(node.memory.cells) == 3


def test_wall_projection_metadata_and_unmodified_collision_snapshot():
    node, source = fixture()
    node.localized = node.wall_enabled = True
    node.stamp = source.header.stamp
    node.points_cache_key = None
    node.points_pub = Mock()
    node.display_cells_pub = Mock()
    node.display_cells_pub.get_subscription_count.return_value = 1
    node.memory.resolution = .05
    node.motion = Mock()
    node.walls = Mock()
    node.walls.merged_keys.return_value = {(20, -1)}
    node.merged_wall_mask = lambda rows: RememberedObstacles.merged_wall_mask(node, rows)
    node.geometry_snapshot = lambda: np.array([[1.025, -.025, 1., 0., 0., .15, .25],
                                               [.825, -.025, 5., 0., 0., .15, .25]])
    RememberedObstacles.publish_display_cells(node)
    cloud = node.display_cells_pub.publish.call_args.args[0]
    assert cloud.point_step == 20 and cloud.row_step == len(cloud.data) == 40
    assert cloud.fields[-1].name == 'merged_wall'
    assert list(np.frombuffer(cloud.data,dtype='<f4').reshape(-1,5)[:,4]) == [1., 0.]
    RememberedObstacles.publish_points(node)
    protected = node.points_pub.publish.call_args.args[0]
    assert protected.width == 2 and protected.point_step == 12
    np.testing.assert_allclose(np.frombuffer(protected.data,dtype='<f4').reshape(-1,3)[:,0],
                               [1.025,.825])
