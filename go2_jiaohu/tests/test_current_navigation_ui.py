"""UI integration checks: no ROS context, devices, goals or robot commands."""
import os
from types import SimpleNamespace
import pytest

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
from PyQt5.QtCore import QObject, Qt, pyqtSignal
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import QTabWidget, QWidget
from go2_ui.navigation import navigation_page as page_module
from go2_ui.navigation.ros_bridge import RosNavigationWorker
from go2_ui.navigation.rviz_view import rviz_config_path
from tests.test_dashboard_interaction import dashboard


@pytest.fixture(autouse=True)
def existing_stack_by_default(monkeypatch):
    # UI tests must never discover or start the physical robot's stack.
    from go2_navigation import runtime_guard
    monkeypatch.setattr(runtime_guard, 'navigation_network_error', lambda: '')
    monkeypatch.setattr(runtime_guard, 'conflicting_navigation_processes', lambda **kwargs: [9000])


class DisplayWorker(QObject):
    map_updated = pyqtSignal(object)
    pose_updated = pyqtSignal(float, float, float)
    path_updated = pyqtSignal(object)
    status_updated = pyqtSignal(str, str)
    feedback_updated = pyqtSignal(float, str)
    goal_finished = pyqtSignal(bool, str)
    map_saved = pyqtSignal(bool, str)
    log_message = pyqtSignal(str)
    terrain_publishers_updated = pyqtSignal(int)
    capabilities_updated = pyqtSignal(object)
    control_finished = pyqtSignal(str, bool, str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.commands = []

    def start(self):
        pass

    def enqueue(self, *args):
        self.commands.append(args)

    def stop(self):
        self.enqueue('shutdown')

    def wait(self, *_args):
        return True


def test_page_switches_keep_external_navigation_running(dashboard, monkeypatch):
    app, window = dashboard
    calls = []
    monkeypatch.setattr(page_module, 'RosNavigationWorker', DisplayWorker)
    monkeypatch.setattr(page_module.RvizView, 'start', lambda self: calls.append('rviz view'))
    monkeypatch.setattr(page_module.RvizView, 'shutdown', lambda self: calls.append('rviz close'))
    window.switch_page(1)
    app.processEvents()
    page = window.navigation_page
    assert window.pages.currentWidget() is window.navigation_scroll
    assert window.navigation_scroll.widget() is page
    assert page.mode_combo.currentIndex() == 0
    assert page.rviz_view.parentWidget() is not None
    assert page.findChildren(QTabWidget) == []
    assert not hasattr(page, 'map_canvas')
    assert '2.5D' in page.mode_combo.currentText()
    assert 'SLAM' not in ''.join(page.mode_combo.itemText(i) for i in range(page.mode_combo.count()))
    window.resize(800, 600)
    app.processEvents()
    assert window.width() == 800
    assert window.navigation_scroll.horizontalScrollBar().maximum() > 0
    worker = page.worker
    page._start_stack()  # Existing stack: connect without a duplicate launch.
    page._stop_stack()   # There is no UI-owned launch: do not cancel anything.
    window.switch_page(0)
    app.processEvents()
    assert worker.commands == []
    window.close()
    assert worker.commands == [('shutdown',)]
    assert calls[-1] == 'rviz close'


def test_worker_close_is_display_only_and_soft_cost_is_not_rejected():
    worker = RosNavigationWorker()
    worker.stop()
    assert worker._commands.get_nowait() == ('shutdown', ())
    assert worker._commands.empty()
    worker._map_payload = dict(width=2, height=1, resolution=1., origin_x=0.,
                               origin_y=0., origin_yaw=0., data=bytes([95,100]))
    assert worker._validate_goal(.5,.5,True) == ''
    assert '占用' in worker._validate_goal(1.5,.5,True)


def test_rviz_reads_current_deployed_profile():
    path = rviz_config_path()
    assert path.is_file()
    text = path.read_text()
    assert '/mapping/environment_map' in text
    assert '/visualization/environment_terrain' in text
    assert '/local_costmap/costmap' in text
    assert 'Environment Structure' in text


def test_embedded_profile_preserves_goal_dispatch_and_map_topics():
    import yaml
    from go2_ui.navigation.rviz_view import PROJECT_ROOT, build_ui_rviz_profile, rviz_style_path
    from copy import deepcopy
    source = yaml.safe_load((PROJECT_ROOT / 'ros2_ws/src/go2_lio_navigation/config/lio_environment.rviz').read_text())
    original = deepcopy(source)
    adapted = build_ui_rviz_profile(source)
    assert source == original
    assert adapted['Visualization Manager']['Tools'] == source['Visualization Manager']['Tools']
    assert [p['Class'] for p in adapted['Panels']] == ['nav2_rviz_plugins/Navigation 2']
    assert adapted['Window Geometry']['Hide Left Dock'] is True
    assert adapted['Window Geometry']['Navigation 2']['collapsed'] is False
    assert adapted['Window Geometry']['QMainWindow State']
    assert adapted['Visualization Manager']['Views']['Current']['Target Frame'] == 'base_link'
    assert rviz_style_path().is_file()

    driving = build_ui_rviz_profile(source, 'drive')['Visualization Manager']
    assert source == original
    fixed = driving['Views']['Current']
    assert fixed['Target Frame'] == 'map'
    follow = build_ui_rviz_profile(source, 'follow')['Visualization Manager']['Views']['Current']
    assert follow['Class'] == 'rviz_default_plugins/ThirdPersonFollower'
    assert follow['Target Frame'] == 'base_link'
    assert driving['Tools'] == adapted['Visualization Manager']['Tools']
    by_topic = {d.get('Topic', {}).get('Value'): d for d in driving['Displays']}
    live = by_topic['/visualization/navigation_live_voxels']
    assert live['Style'] == 'Boxes' and live['Color Transformer'] == 'RGB8'
    assert live['Decay Time'] == 0  # Rolling snapshot replaces, rather than stacks, scans.
    assert by_topic['/visualization/navigation_structure_voxels']['Decay Time'] == 0
    assert not by_topic['/mapping/environment_map']['Enabled']
    assert not by_topic['/traversability/terrain_surface']['Enabled']
    assert '/visualization/navigation_ground_surface' not in by_topic
    assert by_topic['/visualization/navigation_structure_voxels']['Style'] == 'Boxes'
    assert not any(d.get('Enabled') and d.get('Style') == 'Flat Squares' for d in driving['Displays'])
    assert by_topic['/safety/body_footprint']['Enabled']
    assert not by_topic['/local_costmap/costmap']['Enabled']
    for mode in ('drive', 'follow', 'overview'):
        displays = build_ui_rviz_profile(source, mode)['Visualization Manager']['Displays']
        paths = [d for d in displays if d['Class'] == 'rviz_default_plugins/Path' and d['Enabled']]
        assert [d['Topic']['Value'] for d in paths] == ['/visualization/navigation_active_path']
        assert paths[0]['Buffer Length'] == 1
        assert all(d['Keep'] == 1 for d in displays if d['Class'] == 'rviz_default_plugins/Odometry')
        clouds = [d['Topic']['Value'] for d in displays
                  if d['Class'] == 'rviz_default_plugins/PointCloud2' and d['Enabled']]
        assert clouds == ['/visualization/navigation_structure_voxels',
                          '/visualization/navigation_structure_voxels_medium',
                          '/visualization/navigation_structure_voxels_far',
                          '/visualization/navigation_live_voxels']
        assert not any(d['Enabled'] for d in displays if d['Class'] == 'rviz_default_plugins/Map')


def test_structure_does_not_republish_voxels_when_only_the_stamp_changes():
    from std_msgs.msg import Header
    from sensor_msgs_py.point_cloud2 import create_cloud_xyz32, read_points

    worker = RosNavigationWorker()
    worker._structure_cloud = None
    published = []
    worker._structure_cloud_pub = SimpleNamespace(publish=published.append)
    points = [(0., 0., -.35), (0., .2, -.35), (.22, 0., -.15), (.22, 0., .50)]
    for stamp in (1, 2):
        header = Header(frame_id='map')
        header.stamp.sec = stamp
        worker._on_driving_structure(create_cloud_xyz32(header, points))
    assert len(published) == 1
    colors = read_points(published[0], field_names=('rgb',))['rgb']
    assert len(set(colors)) == 3


def test_3d_structure_flattens_display_floor_and_preserves_obstacle_height():
    from sensor_msgs.msg import PointField
    from sensor_msgs_py.point_cloud2 import create_cloud, read_points
    from std_msgs.msg import Header
    from go2_ui.navigation.rviz_view import STRUCTURE_VOXEL_SIZE

    worker = RosNavigationWorker()
    worker._structure_cloud = None
    published = []
    worker._structure_cloud_pub = SimpleNamespace(publish=published.append)
    fields = [PointField(name=name, offset=i*4, datatype=PointField.FLOAT32, count=1)
              for i, name in enumerate(('x', 'y', 'z', 'height_above_ground'))]
    points = [(0., 0., -.35, 0.), (.24, 0., -.20, 0.), (.24, 0., -.14, .06), (.24, 0., .0, .20)]
    worker._on_driving_structure(create_cloud(Header(frame_id='map'), fields, points))
    data = read_points(published[0])
    # The two measured floor bands share a visual datum; the obstacle remains
    # 20 cm above it. Metric input is retained for navigation and export.
    assert sorted(data['z']+STRUCTURE_VOXEL_SIZE/2) == pytest.approx([-.275, -.275, -.075])
    assert len(set(data['rgb'])) == 2


def test_tracking_display_clears_on_goal_change_end_and_stale_stream():
    from nav_msgs.msg import Path as NavPath
    from geometry_msgs.msg import PoseStamped
    from unittest.mock import Mock
    worker = RosNavigationWorker()
    worker._node = Mock()
    worker._node.get_clock().now.return_value.nanoseconds = 10_000_000_000
    worker._tracking_display_pub = Mock()
    worker._localization_valid = True
    sent = worker._tracking_display_pub.publish
    def status(key, code):
        info = SimpleNamespace(goal_id=SimpleNamespace(uuid=[key]*16))
        worker._on_navigation_status(SimpleNamespace(status_list=[
            SimpleNamespace(goal_info=info, status=code)]))
    path = NavPath()
    path.header.frame_id = 'odom_lio'
    path.header.stamp.sec = 10
    path.poses = [PoseStamped(), PoseStamped()]
    worker._on_path(path)
    assert not sent.called
    status(1, 2)
    worker._on_path(path)
    assert sent.call_args.args[0] == path
    worker._node.get_clock().now.return_value.nanoseconds += 200_000_000
    status(2, 2)
    assert not sent.call_args.args[0].poses
    worker._on_path(path)
    assert sent.call_count == 2
    path.header.stamp.nanosec = 200_000_000
    worker._on_path(path)
    status(2, 4)
    assert sent.call_count == 4 and not sent.call_args.args[0].poses
    status(3, 2)
    worker._on_path(path)
    worker._path_seen_at -= 1.
    worker._driving_cloud_pub = Mock()
    worker._driving_cloud_pub.get_subscription_count.return_value = 0
    worker._structure_cloud_pub = worker._driving_cloud_pub
    worker._structure_lod_pubs = worker._driving_subs = []
    worker._live_voxels = Mock()
    worker._update_driving_display()
    assert sent.call_count == 6 and not sent.call_args.args[0].poses


def test_external_navigation_reports_planner_failures_and_new_goal_resets_them():
    import time
    worker = RosNavigationWorker()
    def status(key, code):
        info = SimpleNamespace(goal_id=SimpleNamespace(uuid=[key]*16))
        worker._on_navigation_status(SimpleNamespace(status_list=[
            SimpleNamespace(goal_info=info, status=code)]))
    def notice():
        return worker._navigation_notice(time.monotonic())
    error = SimpleNamespace(name='planner_server', msg='GridBased: goal is occupied with no tolerance')
    status(1, 6)
    assert not notice()
    status(2, 2)
    worker._on_planner_log(error)
    assert '机身空间不足' in notice() and '重试' in notice()
    assert '机身空间不足' not in worker._navigation_notice(time.monotonic()+3.)
    status(2, 6)
    assert '中止' in notice() and '机身空间不足' in notice()
    status(3, 2)
    assert not notice()
    worker._on_motion_diagnostics(SimpleNamespace(data='{"stop_reason":"execution_below_gait"}'))
    assert '稳定步速' in notice()
    status(3, 4)
    assert not notice()
    blocked = SimpleNamespace(name='bt_navigator_navigate_to_pose_rclcpp_node',
                              msg='Goal area blocked: no free body orientation at (-0.34, -0.98)')
    worker._on_planner_log(blocked)
    assert not notice()
    status(4, 2)
    worker._on_planner_log(blocked)
    assert '障碍地图' in notice() and '重试' in notice()
    status(4, 4)
    assert not notice()


def test_standalone_driving_view_uses_ui_voxel_sizes_and_drops_unmatched_ground():
    import yaml
    from geometry_msgs.msg import PoseStamped, Transform
    from go2_navigation.driving_cloud import live_scan_stamp, live_voxels
    from go2_ui.navigation.rviz_view import LIVE_VOXEL_SIZE, PROJECT_ROOT, STRUCTURE_VOXEL_SIZE
    from rclpy.time import Time
    from sensor_msgs_py.point_cloud2 import create_cloud_xyz32, read_points
    from std_msgs.msg import Header

    profile = PROJECT_ROOT / 'ros2_ws/src/go2_lio_navigation/config/lio_environment_3d.rviz'
    displays = yaml.safe_load(profile.read_text())['Visualization Manager']['Displays']
    topics = {d.get('Topic', {}).get('Value'): d for d in displays}
    for name, size in (('structure', STRUCTURE_VOXEL_SIZE), ('live', LIVE_VOXEL_SIZE)):
        layer = topics[f'/visualization/standalone_{name}_voxels']
        assert (layer['Color Transformer'], layer['Style'], layer['Size (m)']) == ('RGB8', 'Boxes', size)
    assert '/obstacles/deskewed' not in topics
    assert '/visualization/standalone_ground_surface' not in topics
    assert not topics['/traversability/terrain_surface']['Enabled']

    stamp = Time(seconds=1)
    header = Header(stamp=stamp.to_msg(), frame_id='base_link_3d')
    raw = create_cloud_xyz32(header, [(1., 0., .006), (1., 0., .15), (4., 0., .15)])
    ground = PoseStamped(header=header)
    ground.pose.orientation.w = 1.
    now = Time.from_msg(header.stamp)
    assert live_scan_stamp(raw, None, now) == (None, False)
    assert live_scan_stamp(raw, ground, now) == (now, False)
    transform = Transform()
    transform.rotation.w = 1.
    transform.translation.z = .20
    output = live_voxels(raw, ground, transform)
    assert output.header.frame_id == 'odom_lio' and output.width == 2
    assert max(read_points(output)['x']) > 3.9  # Keep the L1's surrounding view to 6 m.
    assert read_points(output)['z'][0] + LIVE_VOXEL_SIZE / 2 == pytest.approx(.35)


def test_map_window_layout_hides_loaded_nav2_panel(dashboard):
    from PyQt5.QtCore import QByteArray
    from PyQt5.QtWidgets import QMainWindow, QDockWidget
    from go2_ui.navigation.rviz_view import EMBEDDED_WINDOW_STATE
    app, _window = dashboard
    frame = QMainWindow()
    frame.setCentralWidget(QWidget())
    toolbar = frame.addToolBar('Tools')
    toolbar.setObjectName('Tools')
    panel = QDockWidget('Navigation 2')
    panel.setObjectName('Navigation 2')
    panel.setWidget(QWidget())
    frame.addDockWidget(Qt.LeftDockWidgetArea, panel)
    assert frame.restoreState(QByteArray.fromHex(EMBEDDED_WINDOW_STATE.encode()))
    frame.show()
    app.processEvents()
    assert not panel.isVisible()
    assert toolbar.isVisible()
    assert frame.findChild(QDockWidget, 'Navigation 2') is panel
    frame.close()


def test_expanded_map_keeps_emergency_stop_and_sends_no_commands(dashboard, monkeypatch):
    app, window = dashboard
    monkeypatch.setattr(page_module, 'RosNavigationWorker', DisplayWorker)
    monkeypatch.setattr(page_module.RvizView, 'start', lambda self: None)
    monkeypatch.setattr(page_module.RvizView, 'shutdown', lambda self: None)
    window.switch_page(1)
    app.processEvents()
    page = window.navigation_page
    assert page._camera_timer.isActive()
    from PyQt5.QtGui import QPixmap
    frame = QPixmap(160, 90)
    frame.fill(Qt.darkCyan)
    page._camera_preview = lambda: (frame, 'Go2 前置相机')
    page._update_camera_preview()
    assert not page.camera_picture.pixmap().isNull()
    assert page.camera_source.text() == 'Go2 前置相机'
    page._camera_preview = lambda: (None, '相机断流')
    page._update_camera_preview()
    assert page.camera_picture.text() == '等待新画面'
    page.rviz_view.view_selector.setCurrentIndex(1)
    assert not page._camera_timer.isActive()
    assert page.camera_frame.isHidden()
    page.rviz_view.view_selector.setCurrentIndex(0)
    assert page._camera_timer.isActive()
    QTest.mouseClick(page.rviz_view.expand_button, Qt.LeftButton)
    app.processEvents()
    assert page.side_column.isHidden()
    assert not page._camera_timer.isActive()
    assert page.emergency_stop_button.isVisible()
    assert page.rviz_view.expand_button.text() == '恢复侧栏'
    QTest.mouseClick(page.rviz_view.expand_button, Qt.LeftButton)
    app.processEvents()
    assert not page.side_column.isHidden()
    assert page.emergency_stop_button.isVisible()
    assert page.worker.commands == []


def test_rviz_rebinds_when_profile_recreates_native_window(dashboard, monkeypatch):
    from go2_ui.navigation import rviz_view
    app, _ = dashboard
    view = rviz_view.RvizView()
    view._process = SimpleNamespace(state=lambda: rviz_view.QProcess.Running, processId=lambda: 42)
    current = [100]
    handles = []
    view._x11 = SimpleNamespace(find=lambda pid: current[0], close=lambda: None,
        embed=lambda window,parent:handles.append(window),fit=lambda *args:None)
    view._started_at = rviz_view.time.monotonic() - 3.
    view._timer.start()
    view._attach()
    assert view._container is None  # Wait for a stable native window.
    view._candidate_since -= 2.
    view._attach()
    first = view._container
    assert view._window_id == 100
    current[0] = 200
    view._attach()
    view._candidate_since -= 2.
    view._attach()
    assert view._window_id == 200
    assert view._container is not first
    assert handles == [100, 200]
    assert view._timer.isActive()
    view._timer.stop()
    view.deleteLater()
    app.processEvents()


def test_path_is_transformed_to_navigation_map_frame(monkeypatch):
    from go2_ui.navigation import ros_bridge
    monkeypatch.setattr(ros_bridge, 'Time', lambda: None, raising=False)
    worker = RosNavigationWorker()
    worker._display_frame = 'odom_lio'
    transform = SimpleNamespace(transform=SimpleNamespace(
        translation=SimpleNamespace(x=10., y=20.),
        rotation=SimpleNamespace(x=0., y=0., z=0., w=1.)))
    worker._tf_buffer = SimpleNamespace(lookup_transform=lambda target, source, when: transform)
    results = []
    worker.path_updated.connect(results.append)
    pose = SimpleNamespace(pose=SimpleNamespace(position=SimpleNamespace(x=1., y=2.)))
    from unittest.mock import Mock
    worker._node = Mock()
    worker._node.get_clock().now.return_value.nanoseconds = 10_000_000_000
    worker._tracking_display_pub = Mock()
    worker._external_goal_active = worker._localization_valid = True
    header = SimpleNamespace(frame_id='map', stamp=SimpleNamespace(sec=10, nanosec=0))
    worker._on_path(SimpleNamespace(header=header, poses=[pose]))
    assert results == [[(11.,22.)]]


def test_interactive_control_does_not_start_over_navigation(dashboard, monkeypatch):
    from go2_ui.ui import main_control_panel as controls
    _, window = dashboard
    monkeypatch.setattr(controls, '_DEPLOY_MODE', True)
    window.main_panel.motion_start_allowed = lambda: False
    QTest.mouseClick(window.main_panel.voice_btn, Qt.LeftButton)
    assert window.main_panel.speech_ctrl is None
    assert window.main_panel._mode_manager.active is None
    assert '导航正在运行' in window.main_panel.log_top.toPlainText()
