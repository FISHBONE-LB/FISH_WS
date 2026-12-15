"""Scene UI integration: no physical devices, model calls, or ROS contexts."""
import os
import sys
import time
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PyQt5.QtCore import Qt, QEvent, QCoreApplication, QObject
from PyQt5.QtGui import QImage, QPixmap, QColor
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import QApplication, QLabel

from scene_ui import make_preview_window
from go2_ui.scene_preview.scene_page import SCENES, ImageView


@pytest.fixture
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def preview(app):
    window = make_preview_window()
    window.resize(1440, 900)
    window.show()
    app.processEvents()
    yield window
    window.close()
    window.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)


@pytest.fixture
def live(app, monkeypatch):
    from go2_ui.ui import main_control_panel as controls
    from go2_ui.ui.right_panel import DepthWidget
    from go2_ui.navigation import navigation_page as navigation
    from tests.test_current_navigation_ui import DisplayWorker
    from go2_ui.scene_preview.dashboard import SceneDashboard
    monkeypatch.setattr(controls.VideoWidget, "_start_camera", lambda self: None)
    monkeypatch.setattr(DepthWidget, "_start_realsense", lambda self: None)
    monkeypatch.setattr(navigation, "RosNavigationWorker", DisplayWorker)
    monkeypatch.setattr(navigation.NavigationPage, "_autostart", lambda self: None)
    monkeypatch.setattr(navigation.RvizView, "start", lambda self: None)
    monkeypatch.setattr(navigation.RvizView, "shutdown", lambda self: None)
    previous_style = app.styleSheet()
    app.setStyleSheet((Path(__file__).parents[1]/"go2_ui/resources/qss/cyber_blue.qss").read_text())
    window = SceneDashboard()
    window.resize(1440, 900)
    window.show()
    app.processEvents()
    yield window
    window.close()
    app.processEvents()
    window.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    app.setStyleSheet(previous_style)


def test_preview_does_not_import_device_backends():
    # Separate interpreter: other integration fixtures import the live classes.
    import subprocess
    result = subprocess.run([sys.executable, "-c",
        "import scene_ui, sys; "
        "assert 'go2_ui.ui.main_control_panel' not in sys.modules; "
        "assert 'go2_ui.navigation.ros_bridge' not in sys.modules; "
        "assert 'pyrealsense2' not in sys.modules"], check=False)
    assert result.returncode == 0


@pytest.mark.parametrize("scene", list(SCENES))
def test_scene_buttons_change_views_and_honest_status(preview, scene):
    page = preview.scene_page
    QTest.mouseClick(page.scene_buttons[scene], Qt.LeftButton)
    assert page.scene == scene
    for index, (title, _) in enumerate(SCENES[scene]["slots"]):
        assert page.feature_cards[index].title.text() == title
    assert page.arm_card.isVisible()
    assert page.arm_card.badge.text() == "待接入"
    assert not page.arm_button.isEnabled()
    assert page.metric_values[2].text() == SCENES[scene]["metrics"][1][1]
    assert all(btn.isHidden() for btn in (page.follow_button, page.follow_start, page.follow_stop, page.exit_button))
    assert page.tracking_button.isVisible() == (scene == "campus")
    assert page.color_view.image is None


def test_preview_navigation_and_actions_are_explicitly_disconnected(preview):
    page = preview.scene_page
    page.navigation_button.click()
    assert page.workspace.currentIndex() == 1
    page.emergency_button.click()
    assert "未发送实机急停" in page.events.toPlainText()
    page.navigation_button.click()
    assert page.workspace.currentIndex() == 0
    page.read_button.click()
    assert "暂无识别结果" in page.events.toPlainText()


@pytest.mark.parametrize("size", [(1440, 900), (1280, 720), (800, 600)])
def test_small_screens_keep_controls_accessible(preview, app, size):
    preview.resize(*size)
    app.processEvents()
    page = preview.scene_page
    assert preview.width() == size[0]
    assert page.emergency_button.isVisible()
    assert page.emergency_button.geometry().right() < page.width()
    if size[0] == 1440:
        assert page.monitor_scroll.verticalScrollBar().maximum() == 0
    if size[0] == 800:
        assert page.monitor_scroll.horizontalScrollBar().maximum() > 0
    assert page.monitor_scroll.verticalScrollBar().maximum() == 0


@pytest.mark.parametrize("size", [(1920, 1080), (1440, 900), (1280, 720), (1024, 600)])
def test_styled_dashboard_fits_all_scenes_and_camera_uses_space(live, app, size):
    live.resize(*size)
    live.switch_page(1)
    page = live.scene_page
    for scene in SCENES:
        page.scene_buttons[scene].click()
        for _ in range(6):
            app.processEvents()
        assert live.width() == size[0] and live.height() == size[1]
        assert page.monitor_scroll.verticalScrollBar().maximum() == 0
        assert page.monitor_scroll.horizontalScrollBar().maximum() == 0
        assert page.data_card.height() >= page.data_card.minimumSizeHint().height()
        for card in (page.data_card, page.arm_card):
            for widget in card.findChildren(QLabel):
                if widget.parentWidget() is card and widget.isVisible():
                    assert card.rect().contains(widget.geometry())
        assert page.arm_button.parentWidget() is page._balanced_layout.right_rail
        assert page._balanced_layout.right_rail.rect().contains(page.arm_button.geometry())
        view = page.color_view
        scale = min(view.width()/640, view.height()/480)
        # Native D435i 4:3 uses most of the area; the former shallow viewport
        # used only ~34% even at 1920x1080.
        assert (640*480*scale*scale)/(view.width()*view.height()) >= .75


@pytest.mark.parametrize("size", [(1200, 760), (1280, 800), (1920, 1080)])
def test_real_desktop_camera_proportions_and_smaller_map(live, app, size):
    # The user's 1280x800 desktop leaves a roughly 1200x760 app area after the
    # dock/panel. Include this size rather than testing only 16:9 windows.
    frame = QImage(640, 480, QImage.Format_RGB888)
    frame.fill(QColor("#335566"))
    live.switch_page(1)
    page = live.scene_page
    page.snapshot = lambda: {"color": frame, "depth": frame}
    for scene in SCENES:
        live.resize(*size)
        page.scene_buttons[scene].click()
        for _ in range(8):
            app.processEvents()
            page.refresh()
        assert page.monitor_scroll.verticalScrollBar().maximum() == 0
        assert page.monitor_scroll.horizontalScrollBar().maximum() == 0
        for view in (page.color_view, page.depth_view):
            scale = min(view.width()/640, view.height()/480)
            area = 640*480*scale*scale
            # Moderate margins are intentional: keep the frame complete while
            # reserving more width for the central auxiliary views.
            assert area/(view.width()*view.height()) >= .8
        balanced = page._balanced_layout
        assert balanced.left_rail.width() == balanced.right_rail.width()
        assert 146 < balanced.right_rail.width() <= 210
        assert .70 <= page.workspace.width() / page.width() <= .78
        assert page.map_card.height()/page.monitor_scroll.widget().height() <= .34


def test_rgb_borders_move_to_map_without_shrinking_depth_or_face(live, app):
    live.switch_page(1)
    page = live.scene_page
    page.timer.stop()
    frame = QImage(640, 480, QImage.Format_RGB888)
    frame.fill(QColor("#335566"))
    page.snapshot = lambda: {"color": frame}
    page.refresh()
    for size in [(1200, 760), (1280, 800), (1024, 600), (1280, 800)]:
        live.resize(*size)
        for _ in range(8):
            app.processEvents()
        assert page.monitor_scroll.verticalScrollBar().maximum() == 0
        if size == (1024, 600):
            assert page.map_card.height() == 100
            continue
        # Check the actual rendered pixels, including the first and last row.
        rgb = page.color_view.grab().toImage()
        for y in (0, rgb.height() - 1):
            assert rgb.pixelColor(rgb.width() // 2, y) == QColor("#335566")
        assert abs(rgb.width() * .75 - rgb.height()) <= 1
        transferred = page.map_card.height() - 116
        assert transferred > 0 and page.map_card.height() == page.data_card.height()
        original_rows = page.streams.geometry().height() - page.streams.verticalSpacing() + transferred
        top = round(original_rows * .4)
        assert page.depth_card.height() == page.feature_cards[0].height() == top
        assert page.arm_card.height() == page.feature_cards[1].height() == original_rows - top - transferred


@pytest.mark.parametrize("size", [(1024, 600), (1280, 800), (1440, 900), (1920, 1080)])
def test_rail_controls_share_height_evenly_across_scenes(preview, app, size):
    preview.resize(*size)
    page = preview.scene_page
    layout = page._balanced_layout
    for scene in ("campus", "power", "forest", "campus"):
        page.scene_buttons[scene].click()
        for _ in range(3):
            app.processEvents()
        left = [*page.scene_buttons.values(), page.read_button,
                page.face_button if scene == "campus" else layout.visual_hint, layout.device_tag]
        right = [page.tracking_button if scene == "campus" else layout.context_button,
                 page.lock_button if scene == "campus" else layout.context_hint,
                 page.arm_button, page.navigation_button, page.emergency_button, layout.logs_button]
        for a, b in zip(left, right):
            assert a.isVisible() and b.isVisible()
            assert abs(a.geometry().center().y() - b.geometry().center().y()) <= 1
        centers = [item.geometry().center().y() for item in left]
        # The second group heading occupies the gap between rows 3 and 4.
        steps = [centers[i+1] - centers[i] for i in (0, 1, 3, 4)]
        assert max(steps) - min(steps) <= 2
        assert min(steps) > left[0].height()
        assert centers[-1] - centers[0] >= .74 * layout.left_rail.height()


def test_balanced_controls_are_outside_views_and_survive_navigation(preview, app):
    page = preview.scene_page
    balanced = page._balanced_layout
    assert page.face_button.parentWidget() is balanced.left_rail
    assert page.read_button.parentWidget() is balanced.left_rail
    assert page.tracking_button.parentWidget() is balanced.right_rail
    assert page.lock_button.parentWidget() is balanced.right_rail
    assert page.navigation_button.parentWidget() is balanced.right_rail
    assert page.emergency_button.parentWidget() is balanced.right_rail
    for _ in range(4):
        app.processEvents()
    for left, right in ((page.scene_buttons["campus"], page.tracking_button),
                        (page.scene_buttons["power"], page.lock_button),
                        (page.scene_buttons["forest"], page.arm_button),
                        (page.read_button, page.navigation_button),
                        (page.face_button, page.emergency_button)):
        assert left.y() == right.y() and left.height() == right.height()
    page.navigation_button.click()
    assert page.workspace.currentIndex() == 1
    assert page.navigation_button.isVisible() and page.emergency_button.isVisible()
    page.navigation_button.click()
    assert page.workspace.currentIndex() == 0


def test_logs_stay_collapsed_until_clicked_and_do_not_resize_cameras(preview, app):
    page = preview.scene_page
    balanced = page._balanced_layout
    assert not balanced.logs_button.isChecked()
    assert not page.events.isVisible() and balanced.log_drawer.isHidden()
    page.add_event("后台记录，不自动展开")
    assert balanced.log_drawer.isHidden()
    for _ in range(3):
        app.processEvents()
    before = page.color_view.geometry().getRect()
    balanced.logs_button.click()
    app.processEvents()
    assert page.events.isVisible() and "后台记录，不自动展开" in page.events.toPlainText()
    assert page.color_view.geometry().getRect() == before
    balanced.logs_button.click()
    app.processEvents()
    assert balanced.log_drawer.isHidden() and not page.events.isVisible()
    assert page.color_view.geometry().getRect() == before


@pytest.mark.parametrize("size", [(1200, 760), (1280, 800)])
def test_video_refresh_keeps_geometry_stable(live, app, size):
    live.resize(*size)
    live.switch_page(1)
    page = live.scene_page
    page.timer.stop()
    frame = QImage(640, 480, QImage.Format_RGB888)
    frame.fill(QColor("#335566"))
    sample = {"color": frame, "depth": frame, "status": "待机"}
    page.snapshot = lambda: sample
    for _ in range(8):
        page.refresh()
        app.processEvents()
    cards = (page.color_card, page.depth_card, *page.feature_cards, page.arm_card)
    widgets = (*cards, page.color_view, page.depth_view, page.right_container)
    initial = [widget.geometry().getRect() for widget in widgets]

    class Events(QObject):
        resized = 0
        layouts = 0

        def eventFilter(self, obj, event):
            if event.type() == QEvent.Resize:
                self.resized += 1
            if event.type() == QEvent.LayoutRequest:
                self.layouts += 1
            return False

    events = Events()
    for widget in widgets:
        widget.installEventFilter(events)
    for index in range(40):
        image = QImage(640, 480, QImage.Format_RGB888)
        image.fill(QColor(index, 80, 100))
        sample.update(color=image, depth=image)
        page.refresh()
        app.processEvents()
        assert [widget.geometry().getRect() for widget in widgets] == initial
    assert events.resized == 0
    assert events.layouts == 0
    # Missing frames and source format changes must not resize the page either.
    for image in (None, QImage(1280, 720, QImage.Format_RGB888), frame):
        sample.update(color=image, depth=image)
        page.refresh()
        for _ in range(3):
            app.processEvents()
        assert [widget.geometry().getRect() for widget in widgets] == initial
    assert page.color_view.testAttribute(Qt.WA_OpaquePaintEvent)
    assert page.depth_view.testAttribute(Qt.WA_OpaquePaintEvent)


@pytest.mark.parametrize("pixmap", [False, True])
@pytest.mark.parametrize("dpr", [1, 2])
def test_frame_paint_fills_target_even_with_hidpi_source(app, pixmap, dpr):
    source = QImage(640, 480, QImage.Format_RGB888)
    source.fill(QColor("#ff0000"))
    source.setDevicePixelRatio(dpr)
    view = ImageView()
    view.resize(400, 300)
    view.set_frame(QPixmap.fromImage(source) if pixmap else source)
    view.show()
    app.processEvents()
    rendered = view.grab().toImage()
    assert rendered.pixelColor(5, 5) == QColor("#ff0000")
    assert rendered.pixelColor(395, 295) == QColor("#ff0000")
    view.resize(800, 300)
    app.processEvents()
    rendered = view.grab().toImage()
    # All of the 4:3 frame is preserved, with proportional side margins.
    assert rendered.pixelColor(205, 5) == QColor("#ff0000")
    assert rendered.pixelColor(595, 295) == QColor("#ff0000")
    assert rendered.pixelColor(195, 150) != QColor("#ff0000")
    view.set_frame(None)
    assert view.image is None
    view.close()


def test_no_navigation_creation_until_requested_and_original_home_reused(live):
    assert live.pages.widget(0) is live.home_scroll
    assert any(l.text() == "交互" for l in live.bottom_nav._btns[0].findChildren(QLabel))
    assert any(l.text() == "巡检" for l in live.bottom_nav._btns[1].findChildren(QLabel))
    assert not hasattr(live, "navigation_page")
    live.switch_page(1)
    assert live.pages.currentWidget() is live.scene_page
    assert not hasattr(live, "navigation_page")
    assert live.scene_page.workspace.currentIndex() == 0


def test_real_navigation_is_preserved_and_hiding_does_not_cancel(live):
    live.switch_page(1)
    live.scene_page.navigation_button.click()
    nav = live.navigation_page
    assert live.navigation_scroll.widget() is nav
    assert nav.send_goal_button is not None
    assert nav.cancel_goal_button is not None
    assert nav.save_map_button is not None
    assert nav.emergency_stop_button is not None
    live.scene_page.navigation_button.click()
    assert nav.worker.commands == []
    assert not nav._active
    assert live.scene_page.workspace.currentIndex() == 0
    live.scene_page.navigation_button.click()
    assert live.navigation_page is nav
    assert nav._active


@pytest.mark.parametrize("size", [(1024, 600), (1210, 773), (1280, 800), (1920, 1080)])
def test_autonomous_map_uses_full_workspace_and_restores_rails(live, app, size, monkeypatch):
    from go2_ui.navigation.rviz_view import RvizView
    starts = []
    monkeypatch.setattr(RvizView, "start", lambda view: starts.append((view.isVisible(), view.size())))
    live.resize(*size)
    live.switch_page(1)
    page = live.scene_page
    layout = page._balanced_layout
    assert page.navigation_button.text() == "自主导航"
    layout.logs_button.click()
    page.navigation_button.click()
    nav = live.navigation_page
    view = nav.rviz_view
    for _ in range(6):
        app.processEvents()
    assert layout.nav_rail.isVisible() and layout.right_rail.isHidden()
    assert layout.left_rail.isHidden() and layout.log_drawer.isHidden()
    assert not nav.side_column.isVisible() and not nav._camera_timer.isActive()
    assert view.size() == nav.size() == live.navigation_scroll.viewport().size()
    assert starts == [(True, view.size())]
    assert not view.legend.isVisible() and not view.expand_button.isVisible()
    for widget in (view.view_selector, view.reset_button, layout.controls_button,
                   nav.restart_button, nav.stop_navigation_button,
                   page.navigation_button, page.emergency_button, layout.logs_button):
        assert widget.isVisible() and widget.parentWidget() is layout.nav_rail
        assert layout.nav_rail.rect().contains(widget.geometry())
    view.view_selector.setCurrentIndex(1)
    assert view.view_mode == "overview"
    before = view.size()
    layout.controls_button.click()
    app.processEvents()
    assert nav.controls_dialog.isVisible() and not nav.controls_dialog.isModal()
    assert nav.send_goal_button.isVisible() and nav.cancel_goal_button.isVisible()
    assert nav.save_map_button.isVisible() and nav.stop_button.isVisible()
    assert not nav.send_goal_button.autoDefault()
    assert page.page_title.text() == "自主导航"
    assert view.size() == before
    page.navigation_button.click()
    for _ in range(5):
        app.processEvents()
    assert not nav.controls_dialog.isVisible() and not layout.nav_rail.isVisible()
    assert page.page_title.text() == "场景巡检工作台"
    assert layout.left_rail.isVisible() and layout.right_rail.isVisible()
    assert page.navigation_button.text() == "自主导航"
    assert page.emergency_button.parentWidget() is layout.right_rail
    assert page.emergency_button.height() == page.face_button.height()
    assert nav.worker.commands == []
    page.navigation_button.click()
    page.emergency_button.click()
    assert nav.worker.commands == [("emergency_stop",)]


def test_startup_failure_visible_without_opening_navigation_controls(live, app):
    live.resize(1210, 773)
    live.switch_page(1)
    page = live.scene_page
    layout = page._balanced_layout
    page.navigation_button.click()
    nav = live.navigation_page
    for _ in range(5):
        app.processEvents()
    before = nav.rviz_view.size()
    reason = "导航未启动：机器狗尚未站稳（机身高度 0.072 m，要求至少 0.18 m）。"
    nav._startup_failed("导航启动失败 / 已退出：" + reason)
    app.processEvents()
    assert layout.nav_alert.isVisible() and reason in layout.nav_alert.text()
    assert reason in page.events.toPlainText()
    assert nav.rviz_view.size() == before
    assert not layout.log_drawer.isVisible() and not nav.controls_dialog.isVisible()
    page.navigation_button.click()
    assert not layout.nav_alert.isVisible()
    page.navigation_button.click()
    assert layout.nav_alert.isVisible()
    nav._on_navigation_status("ready", "已就绪")
    assert not layout.nav_alert.isVisible()
    assert nav.worker.commands == []


@pytest.fixture
def map_controls(live, monkeypatch):
    from tests.test_navigation_autostart import LaunchProcess
    from go2_navigation import runtime_guard
    monkeypatch.setattr(runtime_guard, "navigation_network_error", lambda: "")
    monkeypatch.setattr(runtime_guard, "conflicting_navigation_processes", lambda **kw: [])
    live.switch_page(1)
    live.scene_page.navigation_button.click()
    nav = live.navigation_page
    nav._close_process = LaunchProcess()
    nav._launch_process = LaunchProcess()
    nav._launch_process.running = True
    nav.worker.isRunning = lambda: False
    nav.worker.status_updated.emit("ready", "就绪")
    return nav


def test_map_restart_waits_for_shutdown_and_launcher_exit(map_controls, app):
    from PyQt5.QtCore import QProcess
    nav = map_controls
    old_worker = nav.worker
    nav.restart_button.click()
    nav.restart_button.click()
    assert old_worker.commands == [("emergency_stop",)]
    assert len(nav._close_process.starts) == 1
    assert not nav.send_goal_button.isEnabled()
    nav._close_process.running = False
    nav._finish_close(True, "已关闭")
    app.processEvents()
    assert not nav._launch_process.starts
    nav._launch_process.running = False
    nav._on_process_finished(0, QProcess.NormalExit)
    app.processEvents()
    assert len(nav._launch_process.starts) == 1
    assert nav._launch_process.starts[0][1][0].endswith("/stack_launcher.py")
    assert nav.worker is not old_worker and nav.worker.commands == []
    assert not nav._navigation_closed


@pytest.mark.parametrize("action", ["stop", "failed", "hide", "emergency"])
def test_map_restart_cannot_resume_after_interruption(map_controls, live, app, action):
    nav = map_controls
    nav.restart_button.click()
    if action == "stop":
        nav.stop_navigation_button.click()
    if action == "hide":
        live.scene_page.navigation_button.click()
    if action == "emergency":
        live.scene_page.emergency_button.click()
    nav._launch_process.running = nav._close_process.running = False
    nav._finish_close(action != "failed", "关闭结果")
    app.processEvents()
    assert len(nav._close_process.starts) == 1 and not nav._launch_process.starts
    assert not nav._restart_after_close
    assert nav._close_failed == (action == "failed")


def test_map_stop_stays_closed_until_operator_restarts(map_controls, live, app):
    nav = map_controls
    nav.mode_combo.setCurrentIndex(1)
    assert not nav.restart_button.isEnabled()
    nav.mode_combo.setCurrentIndex(0)
    nav.stop_navigation_button.click()
    nav.stop_navigation_button.click()
    assert len(nav._close_process.starts) == 1
    assert nav.worker.commands == [("emergency_stop",)]
    nav._launch_process.running = nav._close_process.running = False
    nav._finish_close(True, "已停止")
    live.scene_page.navigation_button.click()
    live.scene_page.navigation_button.click()
    app.processEvents()
    assert nav._navigation_closed and not nav._autostart_timer.isActive()
    assert not nav._launch_process.starts
    nav.restart_button.click()
    assert len(nav._launch_process.starts) == 1
    assert len(nav._close_process.starts) == 1


def test_scene_switch_waits_for_follow_to_release_camera(live, monkeypatch):
    monkeypatch.setattr(live.main_panel, "enter_safe_idle", lambda: False)
    live.scene_page.scene_buttons["power"].click()
    assert live.scene_page.scene == "campus"
    assert live.scene_page.scene_buttons["campus"].isChecked()
    assert "停止人体跟随" in live.scene_page.events.toPlainText()
    live.scene_page.navigation_button.click()
    assert not live.scene_page.navigation_button.isChecked()
    assert not hasattr(live, "navigation_page")


def test_read_routes_to_existing_controller_and_results(live, monkeypatch):
    calls = []
    monkeypatch.setattr(live.main_panel, "_on_refresh_scene", lambda: calls.append("read"))
    live.switch_page(1)
    live.scene_page.read_button.click()
    assert calls == ["read"]
    live.right_panel.analysis_widget.analysis_box.setPlainText("设备标识 A01")
    assert live.scene_page.analysis.toPlainText() == "设备标识 A01"
    live.main_panel.log_top.append("相机连接失败")
    assert "相机连接失败" in live.scene_page.events.toPlainText()


def test_follow_preview_respects_navigation_ownership(live, monkeypatch):
    calls = []
    monkeypatch.setattr(live, "_motion_start_allowed", lambda: False)
    monkeypatch.setattr(live.main_panel, "_select_mode", calls.append)
    live.scene_page.follow_button.click()
    assert calls == []
    monkeypatch.setattr(live, "_motion_start_allowed", lambda: True)
    live.scene_page.follow_button.click()
    assert calls == ["人体跟随"]


def test_global_emergency_works_without_opening_navigation(live):
    live.switch_page(1)
    live.scene_page.emergency_button.click()
    assert live.navigation_page.worker.commands == [("emergency_stop",)]
    assert not live.navigation_page._active
    assert not live.navigation_page._autostart_timer.isActive()
    assert live.scene_page.workspace.currentIndex() == 0


def test_camera_snapshot_expires_and_never_uses_go2_fallback(live, monkeypatch):
    depth = live.right_panel.depth_widget
    depth._running = True
    depth._color_frame_time = depth._depth_frame_time = time.monotonic()
    depth._buf_color_bgr = np.zeros((2, 3, 3), dtype=np.uint8)
    depth._buf_depth_w, depth._buf_depth_h = 3, 2
    depth._buf_depth_bytes = bytes(18)
    data = live._snapshot()
    assert data["color"].width() == data["depth"].width() == 3
    # A Go2 preview must never stand in for a missing D435i color frame.
    monkeypatch.setattr(live.main_panel.video_widget, "preview_frame", lambda: (QImage(3, 2, QImage.Format_RGB888), "Go2"))
    depth._color_frame_time = depth._depth_frame_time = time.monotonic()-3
    data = live._snapshot()
    assert data["color"] is None
    assert data["depth"] is None
    depth._running = False
